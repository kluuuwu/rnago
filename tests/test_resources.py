"""Tests of `rnago setup`, `download`, `unpack` and `record`, entirely offline."""
import gzip
import hashlib
import io
import json
import os
import subprocess
import tarfile
import types
import urllib.error
import zipfile
from pathlib import Path

import pytest
import zstandard

from rnago import resources


def tar(files):
    """Bytes of a tar archive. Values are bytes (file) or ("link", target) (symbolic link)."""
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as archive:
        for name, value in files.items():
            info = tarfile.TarInfo(name)
            if isinstance(value, tuple):
                info.type = tarfile.SYMTYPE
                info.linkname = value[1]
                archive.addfile(info)
            else:
                info.size = len(value)
                info.mode = 0o644
                archive.addfile(info, io.BytesIO(value))
    return data.getvalue()


def gz(files):
    return gzip.compress(tar(files))


def conda(files, *, zstd=True):
    """Bytes of a conda package (.conda with zstd payload, or .tar.bz2)."""
    raw = tar(files)
    if not zstd:
        import bz2
        return bz2.compress(raw)
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("pkg-example.tar.zst", zstandard.ZstdCompressor().compress(raw))
    return data.getvalue()


MAC, LINUX = ("Darwin", "arm64"), ("Linux", "x86_64")
TOOLS = ("cmscan", "cmalign", "cmfetch", "cmpress")
RNASTRUCTURE = {"bin/partition": b"partition", "bin/ProbabilityPlot": b"plot",
                "share/rnastructure/data_tables/rna.stack.dg": b"table", "bin/other": b"not needed"}
SOURCES = {
    **{resources.MODEL + name: b"model file " + name.encode() for name in
       ("config.json", "model.safetensors", "tokenizer_config.json", "vocab.txt", "README.md")},
    resources.RNAFORMER_CODE: gz({"RNAformer-196e7dea/LICENSE": b"Apache",
                                  "RNAformer-196e7dea/RNAformer/model/RNAformer.py": b"",
                                  "RNAformer-196e7dea/README.md": b"not needed"}),
    resources.RNAFORMER_FILES + "RNAformer_32M_state_dict_bprna.pth": b"checkpoint",
    resources.RNAFORMER_FILES + "RNAformer_32M_config_bprna.yml": b"config: 1\n",
    resources.RFAM.url: gzip.compress(b"INFERNAL 1\nmodel\n//\n"),
}
PACKAGE_BYTES = {
    MAC: {
        "rnastructure": conda(RNASTRUCTURE),
        "infernal": conda({f"bin/{tool}": tool.encode() for tool in TOOLS}, zstd=False),
    },
    LINUX: {
        "rnastructure": conda(RNASTRUCTURE),
        "infernal": conda({f"bin/{tool}": tool.encode() for tool in TOOLS}, zstd=False),
        "libstdcxx": conda({"lib/libstdc++.so.6.0.33": b"library",
                            "lib/libstdc++.so.6": ("link", "libstdc++.so.6.0.33"),
                            "lib/absolute.so": ("link", "/etc/passwd"), "lib/../escape": b"escaped",
                            "lib/parent.so": ("link", "../secret"), "share/doc": b"not needed"}),
        "libgcc": conda({"lib/libgcc_s.so.1": b"library"}),
    },
}


def item(url, content):
    return resources.Item(url, len(content), hashlib.sha256(content).hexdigest())


@pytest.fixture
def offline(monkeypatch):
    """Replace upstream URLs, sizes, hashes and cmpress with small local stand-ins."""
    monkeypatch.delenv("RNAGO_RFAM_ARCHIVE", raising=False)
    monkeypatch.setattr(resources.platform, "system", lambda: MAC[0])
    monkeypatch.setattr(resources.platform, "machine", lambda: MAC[1])
    orig_packages = resources.PACKAGES
    packages = {orig_packages[system][name].url: content
                for system, table in PACKAGE_BYTES.items() for name, content in table.items()}
    for name, table in (("RNET", resources.RNET), ("RNAFORMER", resources.RNAFORMER)):
        monkeypatch.setattr(resources, name, {key: item(source.url, SOURCES[source.url])
                                              for key, source in table.items()})
    monkeypatch.setattr(resources, "RFAM", item(resources.RFAM.url, SOURCES[resources.RFAM.url]))
    monkeypatch.setattr(resources, "DATABASE", item("", gzip.decompress(SOURCES[resources.RFAM.url])))
    monkeypatch.setattr(resources, "PACKAGES", {
        system: {name: item(orig_packages[system][name].url, content) for name, content in table.items()}
        for system, table in PACKAGE_BYTES.items()
    })

    def press(command, **options):
        for name in resources.DATABASE_INDEX:
            (Path(options["cwd"]) / name).write_bytes(b"index")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(resources.subprocess, "run", press)
    monkeypatch.setattr(resources.time, "sleep", lambda seconds: None)

    def get(source, path):
        path.write_bytes(packages[source.url] if source.url in packages else SOURCES[source.url])
    return get


@pytest.mark.parametrize("system", [MAC, LINUX])
def test_setup_places_every_file_and_continues_a_finished_setup(monkeypatch, tmp_path, offline, capsys, system):
    monkeypatch.setattr(resources.platform, "system", lambda: system[0])
    monkeypatch.setattr(resources.platform, "machine", lambda: system[1])
    root = tmp_path / "resources"
    resources.setup_dir(root, offline)
    expected = {"RNAformer", "Rfam.cm", "Rfam.cm.gz", *resources.DATABASE_INDEX,
                "infernal", "ribonanzanet-ss", "rnastructure", "sources.json"} | ({"lib"} if system == LINUX else set())
    assert {p.name for p in root.iterdir()} == expected
    assert (root / "ribonanzanet-ss/model.safetensors").read_bytes() == b"model file model.safetensors"
    assert (root / "RNAformer/LICENSE").read_bytes() == b"Apache"
    assert (root / "RNAformer/RNAformer/model/RNAformer.py").is_file()
    assert not (root / "RNAformer/README.md").exists()
    assert (root / "RNAformer/models/RNAformer_32M_config_bprna.yml").is_file()
    assert (root / "rnastructure/bin/partition").read_bytes() == b"partition"
    assert not (root / "rnastructure/bin/other").exists()
    assert (root / "rnastructure/data_tables/rna.stack.dg").is_file()
    assert (root / "rnastructure/bin/partition").stat().st_mode & 0o111
    assert (root / "infernal/bin/cmpress").stat().st_mode & 0o111
    assert (root / "Rfam.cm").read_bytes() == b"INFERNAL 1\nmodel\n//\n"
    assert capsys.readouterr().out.splitlines()[-1] == "Rfam 15.1: ready"

    entries = resources.locations(root)
    assert entries["rnaformer_dir"] == root.resolve() / "RNAformer/models/RNAformer_32M"
    assert ("library_path" in entries) == (system == LINUX)
    if system == LINUX:
        assert (root / "lib/libstdc++.so.6").read_bytes() == b"library"
        # Use lexists/is_symlink so dangling symlinks cannot pass silently.
        assert not os.path.lexists(root / "lib/absolute.so") and not os.path.lexists(root / "lib/parent.so")
        assert {p.name for p in (root / "lib").iterdir()} == {"libstdc++.so.6.0.33", "libstdc++.so.6", "libgcc_s.so.1"}
        assert not os.path.lexists(root / "escape") and not os.path.lexists(root / "secret")
        assert not os.path.lexists(root / "share")

    def refuse(source, path):
        raise AssertionError("a finished step must not download again")
    steps = 6 if system == LINUX else 5
    resources.setup_dir(root, refuse)
    assert capsys.readouterr().out.count("already present") == steps
    done = json.loads((root / "sources.json").read_text(encoding="utf-8"))
    del done["infernal"]
    (root / "sources.json").write_text(json.dumps(done), encoding="utf-8")
    resources.setup_dir(root, offline)
    assert capsys.readouterr().out.count("already present") == steps - 1


def test_a_refused_rfam_download_does_not_stop_the_setup(tmp_path, offline, capsys):
    root = tmp_path / "resources"

    def refused(source, path):
        if source.url == resources.RFAM.url:
            raise OSError("[Errno 111] Connection refused")
        offline(source, path)
    resources.setup_dir(root, refused)
    assert (root / "rnastructure/bin/partition").is_file() and not (root / "Rfam.cm").exists()
    out = capsys.readouterr().out
    assert "The Rfam database could not be set up" in out and "copy it into" in out and "rnago setup" in out
    with pytest.raises(resources.SetupError, match="Connection refused"):
        resources.setup_dir(root, refused, require_family=True)
    (root / "Rfam.cm.gz").write_bytes(SOURCES[resources.RFAM.url])
    resources.setup_dir(root, refused)
    assert (root / "Rfam.cm").read_bytes() == b"INFERNAL 1\nmodel\n//\n"
    assert capsys.readouterr().out.splitlines()[-1] == "Rfam 15.1: ready"


def test_local_archive_and_cmpress_errors(monkeypatch, tmp_path, offline):
    root = tmp_path / "resources"
    archive = tmp_path / "local.gz"
    monkeypatch.setenv("RNAGO_RFAM_ARCHIVE", str(archive))

    def get(source, path):
        assert source != resources.RFAM
        offline(source, path)

    archive.write_bytes(b"wrong")
    with pytest.raises(resources.SetupError, match="SHA-256"):
        resources.setup_dir(root, get, require_family=True)
    archive.write_bytes(SOURCES[resources.RFAM.url])
    link = tmp_path / "rfam-link.gz"
    link.symlink_to(archive)
    monkeypatch.setenv("RNAGO_RFAM_ARCHIVE", str(link))
    resources.setup_dir(root, get, require_family=True)
    assert (root / "Rfam.cm.gz").read_bytes() == archive.read_bytes()

    index = root / resources.DATABASE_INDEX[-1]
    index.write_bytes(b"wrong")
    with monkeypatch.context() as patch:
        patch.setattr(resources.subprocess, "run", lambda *a, **kw: types.SimpleNamespace(returncode=0, stdout="", stderr=""))
        with pytest.raises(resources.SetupError, match="cmpress did not produce"):
            resources.setup_dir(root, get, require_family=True)
    with monkeypatch.context() as patch:
        def timed_out(*a, **kw):
            raise subprocess.TimeoutExpired("cmpress", 600)
        patch.setattr(resources.subprocess, "run", timed_out)
        with pytest.raises(resources.SetupError, match="timed out"):
            resources.setup_dir(root, get, require_family=True)
    resources.setup_dir(root, get, require_family=True)
    assert index.read_bytes() == b"index"


def test_repair_extracted_files_and_preserve_unrelated_data(monkeypatch, tmp_path, offline):
    monkeypatch.setattr(resources.platform, "system", lambda: LINUX[0])
    monkeypatch.setattr(resources.platform, "machine", lambda: LINUX[1])
    root = tmp_path / "resources"
    resources.setup_dir(root, offline)
    for name in (".setup-personal/data", "Rfam.cm.i1x", "sources.json.part", "infernal/bin/extra"):
        path = root / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"mine")
        path.chmod(0o600)
    damaged = ["ribonanzanet-ss/model.safetensors", "RNAformer/LICENSE", "rnastructure/data_tables/rna.stack.dg",
               "lib/libgcc_s.so.1", "lib/libstdc++.so.6.0.33", "infernal/bin/cmpress", "Rfam.cm.i1f"]
    expected = {root / name: (root / name).read_bytes() for name in damaged}
    for path, data in expected.items():
        path.write_bytes(b"x" * len(data))
    (root / "infernal/bin/cmscan").unlink()
    resources.setup_dir(root, offline, require_family=True)
    assert all(path.read_bytes() == data for path, data in expected.items())
    assert (root / "infernal/bin/cmscan").is_file()
    assert (root / "lib/libstdc++.so.6").is_symlink()
    assert (root / ".setup-personal/data").read_bytes() == (root / "Rfam.cm.i1x").read_bytes() == b"mine"
    assert (root / "sources.json.part").read_bytes() == b"mine"
    assert (root / "infernal/bin/extra").stat().st_mode & 0o777 == 0o600


def test_setup_never_writes_through_links(tmp_path, offline):
    root = tmp_path / "resources"
    root.mkdir()
    victim = tmp_path / "private"
    victim.write_bytes(b"mine")
    for name in ("sources.json", "Rfam.cm", "infernal/bin/cmpress", "ribonanzanet-ss/config.json"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(victim)
    resources.setup_dir(root, offline, require_family=True)
    assert victim.read_bytes() == b"mine"
    tables = root / "rnastructure/data_tables"
    tables.rename(root / "old")
    tables.symlink_to(tmp_path)
    with pytest.raises(resources.SetupError, match="symbolic link"):
        resources.setup_dir(root, offline)
    assert not (tmp_path / "rna.stack.dg").exists()
    root_link = tmp_path / "root-link"
    root_link.symlink_to(tmp_path)
    with pytest.raises(resources.SetupError, match="symbolic link"):
        resources.setup_dir(root_link, offline)


def test_download_retries_verifies_and_bounds_streams(monkeypatch, tmp_path):
    monkeypatch.setattr(resources.time, "sleep", lambda seconds: None)
    wrong = resources.Item("https://example.org/file", 5, "0" * 64)
    path = tmp_path / "file"

    with pytest.raises(resources.SetupError, match="did not provide the expected file"):
        resources.download(path, wrong, lambda s, p: p.write_bytes(b"wrong"))
    assert not path.exists() and list(tmp_path.iterdir()) == []

    attempts = []
    def unreachable(source, p):
        attempts.append(source)
        raise OSError("name or service not known")
    with pytest.raises(resources.SetupError, match="could not download https://example.org/file"):
        resources.download(path, wrong, unreachable)
    assert len(attempts) == 4

    right = b"right"
    valid = resources.Item("https://example.org/file", len(right), hashlib.sha256(right).hexdigest())
    attempts.clear()
    def flaky(source, p):
        attempts.append(source)
        if len(attempts) < 3:
            raise OSError("[Errno 111] Connection refused")
        p.write_bytes(right)
    assert resources.download(path, valid, flaky) is True and len(attempts) == 3

    # 404 fails immediately without retry; 429 is retried.
    attempts.clear()
    path.unlink()
    def not_found(source, p):
        attempts.append(source)
        raise urllib.error.HTTPError(source.url, 404, "Not Found", None, None)
    with pytest.raises(resources.SetupError, match="could not download"):
        resources.download(path, valid, not_found)
    assert len(attempts) == 1

    attempts.clear()
    def rate_limited(source, p):
        attempts.append(source)
        if len(attempts) == 1:
            raise urllib.error.HTTPError(source.url, 429, "Too Many Requests", None, None)
        p.write_bytes(right)
    assert resources.download(path, valid, rate_limited) is True and len(attempts) == 2
    assert resources.download(path, valid, flaky) is False

    # Bounded fetch stops oversized responses at size + 1 bytes and cleans up on KeyboardInterrupt.
    monkeypatch.setattr(resources.urllib.request, "urlopen", lambda req, timeout: io.BytesIO(b"x" * 100))
    oversized = tmp_path / "bounded"
    resources.fetch(valid, oversized)
    assert oversized.stat().st_size == valid.size + 1
    oversized.unlink()

    class InterruptedStream:
        def __init__(self):
            self.n = 0
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            pass
        def read(self, size=-1):
            self.n += 1
            if self.n == 1:
                return b"half"
            raise KeyboardInterrupt
    monkeypatch.setattr(resources.urllib.request, "urlopen", lambda req, timeout: InterruptedStream())
    with pytest.raises(KeyboardInterrupt):
        resources.fetch(valid, tmp_path / "second")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["file"]


def test_download_publishes_only_verified_bytes(monkeypatch, tmp_path):
    monkeypatch.setattr(resources.time, "sleep", lambda seconds: None)
    target = tmp_path / "file"
    target.write_bytes(b"old")
    expected = item("https://example.org/file", b"new")
    attempts = []

    def get(source, part):
        assert target.read_bytes() == b"old" and tmp_path in part.parents
        attempts.append(source)
        if len(attempts) == 1:
            raise urllib.error.HTTPError(source.url, 503, "Unavailable", None, None)
        part.write_bytes(b"bad" if len(attempts) == 2 else b"new")

    resources.download(target, expected, get)
    assert len(attempts) == 3 and target.read_bytes() == b"new"
    assert list(tmp_path.iterdir()) == [target]


def test_fetch_and_payload_error_handling(tmp_path, monkeypatch):
    def refused(*args, **kwargs):
        raise ConnectionRefusedError
    monkeypatch.setattr(resources.urllib.request, "urlopen", refused)
    with pytest.raises(OSError):
        resources.fetch(resources.Item("https://127.0.0.1:9/none", 1, "0" * 64), tmp_path / "x.bin")
    assert list(tmp_path.iterdir()) == []

    bad_conda = tmp_path / "empty.conda"
    with zipfile.ZipFile(bad_conda, "w") as zf:
        zf.writestr("info-only.tar.zst", b"")
    with pytest.raises(resources.SetupError, match="no pkg-\\* payload"):
        with resources.payload(bad_conda):
            pass

    # Non-HTTP URL fails immediately without retrying; NUL paths and redirects to ftp/http downgrade are rejected.
    bad_url = resources.Item("file:///etc/passwd", 1, "0" * 64)
    sleep_calls = []
    monkeypatch.setattr(resources.time, "sleep", lambda s: sleep_calls.append(s))
    with pytest.raises(resources.SetupError, match="unsupported download URL"):
        resources.download(tmp_path / "bad_scheme", bad_url)
    assert sleep_calls == []
    assert not resources._is_safe_rel("a\x00b")
    dir_target = tmp_path / "existing_dir"
    dir_target.mkdir()
    with pytest.raises(resources.SetupError, match="directory"):
        resources.download(dir_target, resources.Item("https://example.org/x", 1, "0" * 64))
    handler = resources._SafeRedirectHandler()
    req = resources.urllib.request.Request("https://example.org/a/b")
    rel = handler.redirect_request(req, None, 302, "Found", {}, "/c/d")
    assert rel.full_url == "https://example.org/c/d"
    for redir in ("ftp://example.org/b", "http://example.org/b"):
        closed = []
        fp = types.SimpleNamespace(close=lambda c=closed: c.append(True))
        with pytest.raises(resources.SetupError, match="unsupported redirect"):
            handler.redirect_request(req, fp, 302, "Found", {}, redir)
        assert closed == [True]


def test_setup_names_the_systems_it_supports(monkeypatch, tmp_path):
    monkeypatch.setattr(resources.platform, "system", lambda: "Windows")
    with pytest.raises(resources.SetupError, match="macOS on Apple Silicon and Linux on x86_64"):
        resources.setup_dir(tmp_path / "resources")
    assert not (tmp_path / "resources").exists()


def test_record_and_program_env(monkeypatch, tmp_path, capsys):
    file = tmp_path / "config.json"
    entries = {"rnet_dir": tmp_path / "model", "datapath": "/tables"}
    assert resources.record(entries, file) == {}
    assert json.loads(file.read_text(encoding="utf-8")) == {"rnet_dir": str(tmp_path / "model"), "datapath": "/tables"}

    file.write_text('{"rnet_dir": "/elsewhere", "datapath": "   "}', encoding="utf-8")
    missing = resources.record({"rnet_dir": tmp_path / "other", "datapath": "/tables", "library_path": "/lib"}, file)
    assert missing == {"datapath": "/tables", "library_path": "/lib"}
    assert json.loads(file.read_text(encoding="utf-8")) == {"rnet_dir": "/elsewhere", "datapath": "   "}
    assert "was not changed" in capsys.readouterr().out

    # Symlinked parent directories (such as /tmp -> /private/tmp on macOS) are allowed for config files.
    real_dir = tmp_path / "real_cfg_dir"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym_cfg_dir"
    sym_dir.symlink_to(real_dir)
    assert resources.record(entries, sym_dir / "config.json") == {}
    assert (real_dir / "config.json").is_file()

    # Corrupt/non-dict/symlink config files raise SetupError.
    file.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(resources.SetupError, match="JSON object"):
        resources.record(entries, file)
    link = tmp_path / "link.json"
    link.symlink_to(file)
    with pytest.raises(resources.SetupError, match="symbolic link"):
        resources.record(entries, link)

    monkeypatch.setattr(resources.platform, "system", lambda: "Linux")
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    assert resources.program_env(tmp_path)["LD_LIBRARY_PATH"] == str(tmp_path / "lib")
