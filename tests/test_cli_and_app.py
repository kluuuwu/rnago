"""Tests of the command line, desktop bridge, configuration, HTML export, packaging and JS viewer."""
import dataclasses
import gzip
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tomllib
import types
from pathlib import Path

import pytest

from rnago import __version__, app, cli, config, core, resources
from rnago.app import PAGE, render

from fakes import config as configuration, intended, sequence

ROOT = Path(__file__).resolve().parents[1]


def make_record(length=40):
    return {
        "id": "x", "sequence": sequence(length), "length": length, "tier": "N",
        "pairs": [[i, j] for i, j, _ in intended(length)], "pseudoknot_pairs": [[1, length]],
        "consensus_pairs": [], "structure": "." * length, "family": None,
        "known_structure": None, "models": ["RibonanzaNet-SS", "RNAformer"],
        "windows": None, "warnings": [], "version": "test",
    }


class Predictor:
    calls = []

    def predict(self, text, use_family=True, use_lookup=True, *, max_length=None):
        Predictor.calls.append((text, use_family, use_lookup, max_length))
        if text.startswith("U"):
            raise RuntimeError("model failure")
        r = make_record(len(text))
        r["sequence"] = text
        return r

    def close(self):
        pass


@pytest.fixture
def predictor(monkeypatch):
    Predictor.calls = []
    monkeypatch.setattr(core, "RnaGo", Predictor)
    monkeypatch.setattr(config, "PROBLEM", None)
    return Predictor


def embedded_raw(page):
    start = page.index('id="prediction">') + len('id="prediction">')
    return page[start:page.index("</script>", start)]


def embedded(page):
    return json.loads(embedded_raw(page))


def test_reads_fasta_csv_and_stdin(monkeypatch, tmp_path):
    fasta = tmp_path / "s.fa"
    fasta.write_bytes(b"\xef\xbb\xbf  >a description\nACGU\nACGU\n\xef\xbb\xbf>b\nGGCC\n")
    assert cli.read_input(fasta) == [("a", "ACGUACGU"), ("b", "GGCC")]

    csv_file = tmp_path / "s.csv"
    csv_file.write_text("\n\n ID , SEQUENCE \n1,ACGU A\n   \n,,\n   ,\ufeffGGCC\n", encoding="utf-8")
    assert cli.read_input(csv_file) == [("1", "ACGUA"), ("sequence4", "GGCC")]

    monkeypatch.setattr(sys, "stdin", io.StringIO("\ufeff>piped\nACGU\nACGU\n"))
    assert cli.read_input("-") == [("piped", "ACGUACGU")]
    monkeypatch.setattr(sys, "stdin", io.StringIO("id,sequence\nfrom_csv,ACGU\n"))
    assert cli.read_input("-") == [("from_csv", "ACGU")]
    txt_csv = tmp_path / "data.txt"
    txt_csv.write_text("id,sequence\nrow1,GGCC\n", encoding="utf-8")
    assert cli.read_input(txt_csv) == [("row1", "GGCC")]

    for name, body, msg in (
        ("empty.fa", ">a\n", "no sequence given for a"),
        ("nohdr.fa", "ACGUACGUAC\n", "header line"),
        ("bad.csv", "id,seq\n1,ACGUACGUAC\n", "sequence"),
        ("dup.csv", "id,ID,sequence\n1,2,ACGUACGUAC\n", "duplicate column"),
        ("extra.csv", "id,sequence\n1,ACGU,EXTRA\n", "extra columns"),
        ("empty.csv", "id,sequence\n", "no sequences"),
    ):
        p = tmp_path / name
        p.write_text(body, encoding="utf-8")
        with pytest.raises(ValueError, match=msg):
            cli.read_input(p)


def test_page_names_stay_safe_and_bounded():
    assert cli.page_name("tRNA-1/2") == "tRNA-1_2"
    assert cli.page_name("...") == "sequence"
    assert cli.page_name("x" * 300) == "x" * 80
    assert cli.page_name(">x" * 40) == "x_" * 39 + "x"
    assert cli.page_name("a" * 79 + ".b") == "a" * 79


def test_predict_writes_json_stdout_stdin_and_pages(predictor, monkeypatch, tmp_path, capsys):
    source = tmp_path / "s.fa"
    source.write_text(">good\nACGUACGUAC\n>bad\nUCGUACGUAC\n", encoding="utf-8")
    pages = tmp_path / "pages"
    out_file = tmp_path / "nested" / "out.json"
    assert cli.main(["predict", "--input", str(source), "--output", str(out_file),
                     "--html", str(pages), "--no-family"]) == 1
    plain = tmp_path / "plain.txt"
    plain.write_text("x", encoding="utf-8")
    assert stat.S_IMODE(out_file.stat().st_mode) == stat.S_IMODE(plain.stat().st_mode)
    records = json.loads(out_file.read_text(encoding="utf-8"))
    assert [r["id"] for r in records] == ["good", "bad"]
    assert "pairs" in records[0] and records[1]["error"] == "RuntimeError: model failure"
    assert Predictor.calls == [("ACGUACGUAC", False, True, None), ("UCGUACGUAC", False, True, None)]
    page = (pages / "0001_good.html").read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>") and embedded(page) == records[0]
    assert not (pages / "0002_bad.html").exists()
    assert "1 prediction and 1 failure" in capsys.readouterr().err

    # Positional input defaults to stdout JSON and omits "and 0 failures".
    Predictor.calls.clear()
    ok_src = tmp_path / "ok.fa"
    ok_src.write_text(">one\nACGUACGUAC\n", encoding="utf-8")
    assert cli.main(["predict", str(ok_src)]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)[0]["id"] == "one"
    assert "wrote 1 prediction\n" in captured.err and "failure" not in captured.err

    # Stdin FASTA (`-`) to stdout.
    monkeypatch.setattr(sys, "stdin", io.StringIO(">from_stdin\nACGUACGUAC\n"))
    assert cli.main(["predict", "-"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["id"] == "from_stdin"


def test_exported_page_escaping_and_validation(monkeypatch, tmp_path):
    rec = make_record()
    page = render(rec)
    assert "<!--PREDICTION-->" not in page and embedded(page) == rec
    assert "<textarea" in page and 'id="family"' in page and "pywebview.api.predict" in page and "fetch(" not in page
    assert PAGE.read_text(encoding="utf-8").count("<!--PREDICTION-->") == 1

    payload = "<!-- <script></script><img onerror=1>"
    escaped = render({**rec, "id": payload})
    assert "<" not in embedded_raw(escaped) and embedded(escaped)["id"] == payload

    with pytest.raises(ValueError):
        render({**rec, "length": float("nan")})

    monkeypatch.setattr(app, "_TEMPLATE_CACHE", app._TEMPLATE_CACHE)
    bad_page = tmp_path / "bad.html"
    bad_page.write_text("<html>no slot</html>", encoding="utf-8")
    monkeypatch.setattr(app, "PAGE", bad_page)
    with pytest.raises(RuntimeError, match="prediction slot"):
        render(rec)


def test_the_window_interface_returns_records_forwards_options_and_hides_internals(predictor):
    api = app.Api(Predictor(), max_length=50)
    # Only `copy` and `predict` should be public so pywebview does not expose internals to JS.
    assert [k for k in dir(api) if not k.startswith("_")] == ["copy", "predict"]
    got = api.predict("acgu\nacguac")
    assert got["length"] == 10 and got["seconds"] >= 0
    assert Predictor.calls == [("ACGUACGUAC", True, True, 50)]

    api.predict("acgu\nacguac", family=False, lookup=False)
    assert Predictor.calls[-1] == ("ACGUACGUAC", False, False, 50)

    for text, exc_type, message in (
        (None, ValueError, "enter an RNA sequence"),
        ("\u00a0 ", ValueError, "enter an RNA sequence"),
        ("UCGUACGUAC", RuntimeError, "model failure"),
        ("ACGU hello", ValueError, "nucleotide letters"),
    ):
        with pytest.raises(exc_type, match=message):
            api.predict(text)

    for bad_max in (9, 10001, 50.5, True):
        with pytest.raises(ValueError, match="between 10 and 10000"):
            app.Api(Predictor(), max_length=bad_max)


def test_window_needs_pywebview_enables_text_select_and_copies(monkeypatch):
    monkeypatch.setitem(sys.modules, "webview", None)
    with pytest.raises(RuntimeError, match=r"pip install '\.\[app\]'"):
        app.run(Predictor())

    created = {}
    fake_webview = types.SimpleNamespace(
        create_window=lambda *a, **kw: created.update(kw),
        start=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "webview", fake_webview)
    app.run(Predictor())
    assert created["text_select"] is True

    copied = []
    with monkeypatch.context() as m:
        m.setattr(app, "_copy_clipboard", lambda text: (copied.append(text), True)[1])
        assert app.Api(Predictor()).copy("(((...)))") is True
    assert copied == ["(((...)))"]

    # Test Linux CLI clipboard fallback when Qt is unavailable.
    with monkeypatch.context() as m:
        m.setattr(app.sys, "platform", "linux")
        m.setattr(app, "_qt_copy", lambda text: False)
        assert app._copy_clipboard(None) is False
        m.setenv("DISPLAY", ":0")
        m.delenv("WAYLAND_DISPLAY", raising=False)
        m.setattr(app.shutil, "which", lambda name: f"/usr/bin/{name}" if name == "xclip" else None)
        seen = []
        m.setattr(app.subprocess, "run", lambda cmd, **kw: seen.append((cmd, kw.get("input"))))
        assert app._copy_clipboard("((..))") is True
        assert seen == [(["xclip", "-selection", "clipboard"], "((..))")]

        # Wayland wl-copy uses --type for text and --clear for empty string.
        seen.clear()
        m.setenv("WAYLAND_DISPLAY", "wayland-0")
        m.setattr(app.shutil, "which", lambda name: f"/usr/bin/{name}" if name == "wl-copy" else None)
        assert app._copy_clipboard("((..))") is True
        assert app._copy_clipboard("") is True
        assert seen == [
            (["wl-copy", "--type", "text/plain;charset=utf-8"], "((..))"),
            (["wl-copy", "--clear"], None),
        ]

    # _qt_copy handles both same-thread and cross-thread customEvent dispatch safely.
    qt_clip = []
    gui_thread = object()
    cur_thread = [gui_thread]

    class FakeSignal:
        def connect(self, fn, *_):
            self.fn = fn

    import enum

    class FakeEvent:
        class Type(enum.Enum):  # non-IntEnum, matching PySide6 >= 6.4
            User = 1000
            MaxUser = 65535
        @staticmethod
        def registerEventType():
            return 65535
        def __init__(self, t):
            self.t = t
        def type(self):
            return self.t

    class FakeObject:
        def moveToThread(self, t):
            self._thread = t
        def deleteLater(self):
            pass

    class FakeApp:
        def __init__(self):
            self.aboutToQuit = FakeSignal()
        @staticmethod
        def instance():
            return fake_app
        @staticmethod
        def closingDown():
            return False
        def thread(self):
            return gui_thread
        def clipboard(self):
            return types.SimpleNamespace(setText=lambda t: qt_clip.append(t))

    fake_app = FakeApp()

    class FakeCore:
        QEvent = FakeEvent
        QObject = FakeObject
        class QThread:
            @staticmethod
            def currentThread():
                return cur_thread[0]
        class QCoreApplication:
            @staticmethod
            def closingDown():
                return False
            @staticmethod
            def postEvent(receiver, event):
                receiver.customEvent(event)

    fake_widgets = types.SimpleNamespace(QApplication=FakeApp)
    monkeypatch.setitem(sys.modules, "qtpy", types.SimpleNamespace(QtCore=FakeCore, QtWidgets=fake_widgets))
    monkeypatch.setitem(sys.modules, "qtpy.QtCore", FakeCore)
    monkeypatch.setitem(sys.modules, "qtpy.QtWidgets", fake_widgets)
    monkeypatch.setattr(app, "_QT_CLIP", None)
    assert app._qt_copy("same-thread") is True
    cur_thread[0] = object()  # simulate worker thread
    assert app._qt_copy("cross-thread") is True
    assert qt_clip == ["same-thread", "cross-thread"]


def test_version_and_help_name_the_components(monkeypatch, capsys):
    monkeypatch.setattr(config, "PROBLEM", None)
    with pytest.raises(SystemExit) as stopped:
        cli.main(["--version"])
    assert stopped.value.code == 0
    assert capsys.readouterr().out == f"rnago {__version__}\n{cli.ATTRIBUTION}\n"
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    out = capsys.readouterr().out
    assert "{setup,app,predict,doctor}" in out and "MultiMolecule (https://multimolecule.danling.org)" in out


def ready(tmp_path):
    """A configuration where every required resource that `doctor` checks exists."""
    for name in ("config.json", "model.safetensors", "vocab.txt", "tokenizer_config.json"):
        (tmp_path / name).write_text("weights", encoding="utf-8")
    prefix = tmp_path / "models" / "RNAformer_32M"
    for suffix in ("_state_dict_bprna.pth", "_config_bprna.yml"):
        path = Path(str(prefix) + suffix)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
    (tmp_path / "RNAformer" / "model").mkdir(parents=True)
    (tmp_path / "RNAformer" / "model" / "RNAformer.py").write_text("", encoding="utf-8")
    for name in ("partition", "ProbabilityPlot"):
        (tmp_path / name).write_text("#!/bin/sh\n", encoding="utf-8")
        (tmp_path / name).chmod(0o755)
    (tmp_path / "tables").mkdir()
    (tmp_path / "tables" / "rna.stack.dg").write_text("table", encoding="utf-8")
    return dataclasses.replace(configuration(tmp_path), datapath=str(tmp_path / "tables"),
                               rnaformer_dir=prefix, rfam_cm=tmp_path / "Rfam.cm",
                               infernal_bin=tmp_path / "infernal")


def ok(*args, **kwargs):
    return types.SimpleNamespace(returncode=0, stdout="ok\n")


def test_doctor_checks_required_optional_strict_and_none_python(monkeypatch, tmp_path, capsys):
    complete = ready(tmp_path)
    monkeypatch.setattr(subprocess, "run", ok)

    monkeypatch.setattr(config, "CFG", dataclasses.replace(complete, rnaformer_dir=Path("/x")))
    assert cli.doctor() == 1
    capsys.readouterr()

    monkeypatch.setattr(config, "CFG", dataclasses.replace(complete, rnaformer_python=None))
    assert cli.doctor() == 1
    assert "MISSING RNAformer import: not configured" in capsys.readouterr().out

    monkeypatch.setattr(config, "CFG", dataclasses.replace(complete, rnastructure_exe=None))
    assert cli.doctor() == 1
    out = capsys.readouterr().out
    assert "MISSING RNAstructure: not configured" in out and "found   Rfam database" not in out

    monkeypatch.setattr(config, "CFG", complete)
    assert cli.doctor() == 0
    out = capsys.readouterr().out
    assert "found   RibonanzaNet-SS" in out and "MISSING Rfam database" in out
    assert "The family search is unavailable; exact lookup is independent of Rfam." in out
    assert "Exact matches are not recognized without the table of known structures." in out
    assert cli.doctor(strict=True) == 1
    capsys.readouterr()

    for suffix in ("", *config.RFAM_INDEX_SUFFIXES):
        (tmp_path / ("Rfam.cm" + suffix)).write_text("x", encoding="utf-8")
    (tmp_path / "infernal").mkdir()
    for tool in cli.INFERNAL_PROGRAMS:
        (tmp_path / "infernal" / tool).write_text("#!/bin/sh\n", encoding="utf-8")
        (tmp_path / "infernal" / tool).chmod(0o755)
    lookup = tmp_path / "known.csv.gz"
    with gzip.open(lookup, "wt", encoding="utf-8") as fh:
        fh.write("entry,sequence,pairs,method,resolution,release_date\n1abc_A,GGGAAACCCC,1-10,x-ray,1.5,2020-01-01\n")
    libs = tmp_path / "lib"
    libs.mkdir()
    monkeypatch.setattr(config, "CFG", dataclasses.replace(complete, lookup=lookup, library_path=libs))
    assert cli.doctor() == 1
    assert "MISSING Linux libraries for RNAstructure" in capsys.readouterr().out
    (libs / "libstdc++.so.6").write_text("so", encoding="utf-8")
    (libs / "libgcc_s.so.1").write_text("so", encoding="utf-8")
    assert cli.doctor(strict=True) == 0

    # Symlinked rnaformer_dir in a separate directory resolves cleanly just like _rnaformer_worker.py.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    rf_link = elsewhere / "rf_link"
    rf_link.symlink_to(complete.rnaformer_dir.parent)
    probe_cmds = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: (probe_cmds.append(a[0]), ok(*a, **kw))[1])
    monkeypatch.setattr(config, "CFG", dataclasses.replace(
        complete, rnaformer_dir=rf_link / "RNAformer_32M", lookup=lookup, library_path=libs))
    assert cli.doctor(strict=True) == 0
    assert str(tmp_path.resolve()) in probe_cmds[-1][2] and "elsewhere" not in probe_cmds[-1][2]


def test_setup_records_locations_keeps_existing_file_and_restores_cfg(monkeypatch, tmp_path, capsys):
    for key in config.FIELDS:
        monkeypatch.delenv("RNAGO_" + key.upper(), raising=False)
    monkeypatch.setattr(config, "CFG", config.CFG)
    monkeypatch.setattr(config, "PROBLEM", None)
    monkeypatch.setattr(resources, "setup_dir",
                        lambda root, get=None, say=None: Path(root).mkdir(parents=True, exist_ok=True))
    monkeypatch.setattr(cli, "doctor", lambda strict=False: 0)
    root, file = tmp_path / "resources", tmp_path / "config.json"
    monkeypatch.setenv("RNAGO_CONFIG", str(file))
    assert cli.main(["setup", "--dir", str(root)]) == 0
    entries = json.loads(file.read_text(encoding="utf-8"))
    assert entries["rnet_dir"] == str(root.resolve() / "ribonanzanet-ss") and "datapath" in entries
    assert config.CFG.rnet_dir == root.resolve() / "ribonanzanet-ss"
    file.write_text('{"rnet_dir": "/elsewhere"}', encoding="utf-8")
    assert cli.main(["setup", "--dir", str(root)]) == 0
    assert json.loads(file.read_text(encoding="utf-8")) == {"rnet_dir": "/elsewhere"}
    out = capsys.readouterr().out
    assert "was not changed" in out and "/elsewhere" not in out and "rnaformer_dir" in out


def test_the_attribution_is_printed_at_startup(monkeypatch, capsys):
    monkeypatch.setattr(config, "PROBLEM", None)
    monkeypatch.setattr(cli, "doctor", lambda strict=False: 0)
    cli.main(["doctor"])
    assert cli.ATTRIBUTION in capsys.readouterr().err


def test_config_loading_and_program_env(monkeypatch, tmp_path):
    for key in config.FIELDS:
        monkeypatch.delenv("RNAGO_" + key.upper(), raising=False)
    file = tmp_path / "config.json"
    monkeypatch.setenv("RNAGO_CONFIG", "~nonexistent_rnago_user_xyz/config.json")
    with pytest.raises(ValueError, match="home directory"):
        config.load_config()
    loop_cfg = tmp_path / "loop.json"
    loop_cfg.symlink_to(loop_cfg)
    monkeypatch.setenv("RNAGO_CONFIG", str(loop_cfg))
    with pytest.raises(ValueError, match="cannot be read"):
        config.load_config()

    monkeypatch.setenv("RNAGO_CONFIG", str(file))
    for content in ("{", "[1, 2]", '{"rnet_dirr": "/x"}', '{"rnet_dir": 5}'):
        file.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match=re.escape(str(file))):
            config.load_config()
    file.write_text('{"rnaformer_python": "~/venv/bin/python", "datapath": "~/tables"}', encoding="utf-8")
    loaded = config.load_config()
    assert loaded.rnaformer_python == os.path.expanduser("~/venv/bin/python")
    assert loaded.datapath == str(Path(os.path.expanduser("~/tables")).absolute())
    monkeypatch.setattr(config, "PROBLEM", f"the configuration file {file} cannot be read")
    with pytest.raises(SystemExit, match="cannot be read"):
        cli.main(["doctor"])

    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    env = dataclasses.replace(configuration(Path("/r")),
                              infernal_bin=Path("/r/infernal/bin"), library_path=Path("/r/lib")).program_env()
    assert env["PATH"] == os.pathsep.join(("/r/infernal/bin", "/usr/bin"))
    assert env["LD_LIBRARY_PATH"] == "/r/lib"


def test_predict_handles_page_close_and_path_errors(predictor, monkeypatch, tmp_path, capsys):
    source = tmp_path / "s.fa"
    source.write_text(">a\n" + "ACGU" * 5 + "\n", encoding="utf-8")
    pages = tmp_path / "pages"
    (pages / "0001_a.html").mkdir(parents=True)
    def cannot_close(self):
        raise OSError("the model is already closed")
    monkeypatch.setattr(Predictor, "close", cannot_close)
    assert cli.main(["predict", "--input", str(source), "--output", str(tmp_path / "out.json"),
                     "--html", str(pages), "--no-family"]) == 1
    assert "pairs" in json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))[0]
    err = capsys.readouterr().err
    assert "the page could not be written" in err and "could not close predictor" in err

    Predictor.calls.clear()
    (tmp_path / "folder").mkdir()
    existing_file = tmp_path / "not_a_dir"
    existing_file.write_text("x", encoding="utf-8")
    for argv, msg in (
        (["predict"], "specify an input"),
        (["predict", str(source), "--input", str(source)], "not both"),
        (["predict", str(source), "--input", ""], "not both"),
        (["setup", "--dir", ""], "--dir must not be empty"),
        (["predict", str(source), "--output", ""], "must not be empty"),
        (["predict", "--input", str(source), "--output", str(tmp_path / "folder")],
         "the output file is a directory"),
        (["predict", "--input", str(source), "--output", str(source)], "different file"),
        (["predict", "--input", str(source), "--output", str(tmp_path / "out2.json"), "--html", ""],
         "must not be empty"),
        (["predict", "--input", str(source), "--output", str(tmp_path / "out2.json"), "--html", str(existing_file)],
         "not a directory"),
        (["app", "--max-length", "9"], "between 10 and 10000"),
        (["app", "--max-length", "10001"], "between 10 and 10000"),
    ):
        with pytest.raises(SystemExit, match=msg):
            cli.main(argv)
    assert Predictor.calls == []

    assert cli.main(["predict", str(source), "-o", str(tmp_path / "ok.json"), "--no-lookup"]) == 0
    assert Predictor.calls == [("ACGU" * 5, True, False, None)]
    assert cli.main(["predict", str(source), "-o", os.devnull, "--no-lookup"]) == 0
    dangling_out = tmp_path / "dangling_out.json"
    dangling_out.symlink_to(tmp_path / "new_sub" / "real.json")
    assert cli.main(["predict", str(source), "-o", str(dangling_out), "--no-lookup"]) == 0
    assert (tmp_path / "new_sub" / "real.json").is_file()
    loop_out = tmp_path / "loop_out.json"
    loop_out.symlink_to(loop_out)
    with pytest.raises(SystemExit, match="cannot be resolved"):
        cli.main(["predict", str(source), "-o", str(loop_out)])


def test_package_metadata_and_bundled_data():
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "version" in meta["project"]["dynamic"]
    assert meta["tool"]["setuptools"]["dynamic"]["version"]["attr"] == "rnago.__version__"
    assert "viewer/index.html" in meta["tool"]["setuptools"]["package-data"]["rnago"]
    assert "data/known_structures.csv.gz" in meta["tool"]["setuptools"]["package-data"]["rnago"]
    assert not (ROOT / "rnago" / "data" / "calibrator.json").exists()
    assert config.DEFAULTS["lookup"].is_file()


def test_viewer_javascript():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is not installed")
    result = subprocess.run([node, "--max-old-space-size=256", str(ROOT / "tests" / "viewer.js")],
                            capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stderr + result.stdout
    assert "2309 records" in result.stdout
