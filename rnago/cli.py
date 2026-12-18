"""rnago command line.

    rnago setup [--dir DIR]
    rnago app [--max-length N]
    rnago predict [INPUT] [-o OUTPUT] [--no-lookup] [--no-family] [--html DIR]
    rnago doctor [--strict]
"""
import argparse
import csv
import gzip
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

from . import ATTRIBUTION, __version__, config, quiet
from .app import DEFAULT_MAX_LENGTH, render
from .config import RFAM_INDEX_SUFFIXES, config_file

FASTA_SUFFIXES = (".fa", ".fasta", ".fna")
INFERNAL_PROGRAMS = ("cmscan", "cmalign", "cmfetch")
_REQUIRED_LOOKUP_COLS = {"entry", "sequence", "pairs", "method", "resolution", "release_date"}
if csv.field_size_limit() < (1 << 24):
    csv.field_size_limit(1 << 24)


def _silence_stream(stream):
    try:
        fd = stream.fileno()
    except (AttributeError, io.UnsupportedOperation, OSError):
        return
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, fd)
    finally:
        os.close(devnull)


def _stderr(message):
    if sys.stderr is None:
        return
    try:
        print(message, file=sys.stderr)
    except BrokenPipeError:
        _silence_stream(sys.stderr)


def _atomic_write_text(path, text):
    """Write text atomically inside path.parent, preserving default umask permissions."""
    with tempfile.TemporaryDirectory(prefix=".rnago-", dir=path.parent) as work:
        part = Path(work) / path.name
        part.write_text(text, encoding="utf-8")
        part.replace(path)


def _format_json_array(records):
    """Compact one-record-per-line JSON array."""
    if not records:
        return "[]\n"
    return "[\n" + ",\n".join(json.dumps(r, allow_nan=False) for r in records) + "\n]\n"


def read_input(path):
    """(id, sequence) pairs from FASTA, CSV (with `sequence` and optional `id`), or `-` (stdin)."""
    is_stdin = str(path) == "-"
    if is_stdin:
        text = sys.stdin.read().replace("\ufeff", "")
        label = "stdin"
        first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        is_fasta = not first or first.startswith(">")
    else:
        p = Path(path)
        text = p.read_text(encoding="utf-8").replace("\ufeff", "")
        label = str(path)
        first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        is_fasta = p.suffix.lower() in FASTA_SUFFIXES or first.startswith(">") or (not first and p.suffix.lower() != ".csv")
    rows = []
    if is_fasta:
        chunks = []
        for line in text.splitlines():
            s = line.strip()
            if s.startswith(">"):
                tokens = s[1:].split()
                rows.append(tokens[0] if tokens else f"sequence{len(rows) + 1}")
                chunks.append([])
            elif s:
                if not rows:
                    raise ValueError("a FASTA file must start with a header line")
                chunks[-1].append(s)
        rows = [(name, "".join("".join(parts).split())) for name, parts in zip(rows, chunks, strict=True)]
    else:
        try:
            lines = text.splitlines(keepends=True)
            start = next((i for i, ln in enumerate(lines) if ln.strip()), len(lines))
            reader = csv.DictReader(io.StringIO("".join(lines[start:]), newline=""))
            if not reader.fieldnames:
                raise ValueError(f"CSV input {label} must have a 'sequence' column")
            norm_names = [f.strip().lower() if isinstance(f, str) else "" for f in reader.fieldnames]
            if "sequence" not in norm_names:
                raise ValueError(f"CSV input {label} must have a 'sequence' column")
            if norm_names.count("sequence") > 1 or norm_names.count("id") > 1:
                raise ValueError(f"CSV input {label} has duplicate column headers")
            reader.fieldnames = norm_names
            for n, row in enumerate(reader, 1):
                extra = row.get(None)
                if extra and any(c is not None and str(c).strip() for c in extra):
                    raise ValueError(f"CSV input {label} row {n} has unexpected extra columns")
                cells = [c for v in row.values() for c in (v if isinstance(v, list) else (v,))]
                if all(c is None or not str(c).strip() for c in cells):
                    continue
                name = (row.get("id") or "").strip() or f"sequence{n}"
                seq = "".join((row.get("sequence") or "").split())
                rows.append((name, seq))
        except csv.Error as e:
            raise ValueError(f"CSV input {label} cannot be read: {e}") from e
    if not rows:
        raise ValueError(f"no sequences found in {label}")
    empty = [i for i, s in rows if not s]
    if empty:
        raise ValueError(f"no sequence given for {', '.join(empty)}")
    return rows


def page_name(name):
    """Safe filename stem of at most 80 characters."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._")[:80].rstrip("._") or "sequence"


def doctor(strict=False):
    """Check installed resources. Returns 1 when a required resource is missing."""
    cfg = config.CFG
    rows = []

    def check(label, path, ok, note=None):
        passed = False
        if path:
            try:
                passed = bool(ok(Path(path)))
            except (OSError, RuntimeError, ValueError):
                passed = False
        rows.append((label, str(path or "not configured"), passed, note))

    check("RibonanzaNet-SS", cfg.rnet_dir,
          lambda p: all((p / f).is_file() for f in ("config.json", "model.safetensors", "vocab.txt", "tokenizer_config.json")))
    check("RNAformer checkpoint and source", cfg.rnaformer_dir,
          lambda p: Path(str(p) + "_state_dict_bprna.pth").is_file()
          and Path(str(p) + "_config_bprna.yml").is_file()
          and len(p.resolve().parents) > 1
          and (p.resolve().parents[1] / "RNAformer" / "model" / "RNAformer.py").is_file())
    check("RNAstructure", cfg.rnastructure_exe,
          lambda p: all((p / f).is_file() and os.access(p / f, os.X_OK) for f in ("partition", "ProbabilityPlot")))
    check("RNAstructure data tables", cfg.datapath, lambda p: (p / "rna.stack.dg").is_file())
    if cfg.library_path is not None:
        check("Linux libraries for RNAstructure", cfg.library_path,
              lambda p: all((p / f).is_file() for f in ("libstdc++.so.6", "libgcc_s.so.1")))

    def table(p):
        try:
            if not p.is_file():
                return False
            with gzip.open(p, "rt", encoding="utf-8-sig", newline="") as fh:
                header = next(csv.reader(fh), None)
                if not header or not _REQUIRED_LOOKUP_COLS.issubset(header):
                    return False
                while fh.read(65536):
                    pass
                return True
        except (OSError, EOFError, UnicodeDecodeError, zlib.error, csv.Error):
            return False

    search = "The family search is unavailable; exact lookup is independent of Rfam."
    check("Rfam database", cfg.rfam_cm, lambda p: all(Path(str(p) + suffix).is_file()
          for suffix in ("", *RFAM_INDEX_SUFFIXES)), search)
    folder = str(cfg.infernal_bin) if cfg.infernal_bin else None
    try:
        infernal_ok = all(shutil.which(tool, path=folder) for tool in INFERNAL_PROGRAMS)
    except (OSError, ValueError):
        infernal_ok = False
    rows.append(("Infernal programs (cmscan, cmalign, cmfetch)", folder or "PATH", infernal_ok, search))
    check("table of known structures", cfg.lookup, table,
          "Exact matches are not recognized without the table of known structures.")

    imported = False
    if cfg.rnaformer_dir and cfg.rnaformer_python:
        try:
            tree = Path(cfg.rnaformer_dir).resolve().parents
        except (OSError, RuntimeError, ValueError):
            tree = ()
        if len(tree) > 1:
            code = (f"import sys; sys.path.insert(0, {str(tree[1])!r}); "
                    "from RNAformer.model.RNAformer import RiboFormer; print('ok')")
            try:
                r = subprocess.run([str(cfg.rnaformer_python), "-c", code],
                                   capture_output=True, text=True, errors="replace", timeout=120)
                lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
                imported = r.returncode == 0 and bool(lines) and lines[-1] == "ok"
            except (OSError, subprocess.TimeoutExpired):
                pass
    rows.append(("RNAformer import", str(cfg.rnaformer_python or "not configured"), imported, None))

    try:
        for label, path, ok, _ in rows:
            print(f"{'found   ' if ok else 'MISSING '}{label}: {path}")
        for note in dict.fromkeys(note for _, _, ok, note in rows if note and not ok):
            print(note)
        sys.stdout.flush()
    except BrokenPipeError:
        _silence_stream(sys.stdout)
        return 0
    return int(any(not ok for _, _, ok, note in rows if strict or note is None))


def predict(a):
    from .core import RnaGo
    if a.source is not None and a.input is not None:
        raise ValueError("specify input either as a positional path or with --input, not both")
    raw_input = a.input if a.input is not None else a.source
    if not raw_input or not str(raw_input).strip():
        raise ValueError("specify an input FASTA/CSV file (or `-` for stdin)")
    input_path = None if raw_input == "-" else Path(raw_input).expanduser()
    output = None
    output_target = None
    direct_output = False
    if a.output is not None:
        if not str(a.output).strip():
            raise ValueError("--output path must not be empty")
        if str(a.output).endswith(os.sep):
            raise ValueError(f"the output file is a directory: {a.output}")
        output = Path(a.output).expanduser().absolute()
        if output.is_dir() or output.name == "..":
            raise ValueError(f"the output file is a directory: {a.output}")
        if output.exists() and not output.is_file():
            mode = output.stat().st_mode
            if stat.S_ISCHR(mode) or stat.S_ISFIFO(mode):
                direct_output = True
            else:
                raise ValueError(f"the output path is not a regular file: {a.output}")
        try:
            resolved_out = output.resolve()
        except RuntimeError as e:
            raise ValueError(f"the output path cannot be resolved: {a.output} ({e})") from e
        if input_path is not None and resolved_out == input_path.resolve():
            raise ValueError("choose a different file for output and input")
        output_target = resolved_out if not direct_output and output.is_symlink() else output
        if direct_output:
            if not os.access(output, os.W_OK):
                raise ValueError(f"the output file is not writable: {a.output}")
        elif output_target.parent.exists() and not os.access(output_target.parent, os.W_OK):
            raise ValueError(f"the output directory is not writable: {output_target.parent}")
    html_dir = None
    if a.html is not None:
        if not str(a.html).strip():
            raise ValueError("--html directory must not be empty")
        html_dir = Path(a.html).expanduser()
        if (html_dir.exists() or html_dir.is_symlink()) and not html_dir.is_dir():
            raise ValueError(f"--html destination is not a directory: {a.html}")
        if html_dir.is_dir() and not os.access(html_dir, os.W_OK):
            raise ValueError(f"--html directory is not writable: {a.html}")

    rows = read_input("-" if input_path is None else input_path)
    if output_target is not None and not direct_output:
        output_target.parent.mkdir(parents=True, exist_ok=True)
    if html_dir is not None:
        html_dir.mkdir(parents=True, exist_ok=True)

    model = RnaGo()
    records, pages, unwritten = [], [], []
    try:
        for n, (name, sequence) in enumerate(rows, 1):
            try:
                record = model.predict(sequence, use_family=not a.no_family, use_lookup=not a.no_lookup)
            except Exception as e:
                record = {"error": f"{type(e).__name__}: {e}"}
            record["id"] = name
            records.append(record)
            if html_dir is not None and "error" not in record:
                try:
                    path = html_dir / f"{n:04d}_{page_name(name)}.html"
                    _atomic_write_text(path, render(record))
                    pages.append(path)
                except (OSError, RuntimeError, ValueError) as e:
                    unwritten.append(f"{name}: {getattr(e, 'strerror', None) or e}")
            _stderr(f"[{n}/{len(rows)}] {name}: " + (record["error"] if "error" in record else
                                                     f"tier {record['tier']}, {len(record['pairs'])} base pairs"))
    finally:
        try:
            model.close()
        except Exception as e:
            _stderr(f"rnago: could not close predictor: {e}")

    payload = _format_json_array(records)
    if output is None:
        try:
            sys.stdout.write(payload)
            sys.stdout.flush()
        except BrokenPipeError:
            _silence_stream(sys.stdout)
            return 0
    elif direct_output:
        output.write_text(payload, encoding="utf-8")
    else:
        _atomic_write_text(output_target, payload)

    failed = sum("error" in r for r in records)
    ok = len(records) - failed
    summary = f"wrote {ok} {'prediction' if ok == 1 else 'predictions'}"
    if failed:
        summary += f" and {failed} {'failure' if failed == 1 else 'failures'}"
    if output is not None:
        summary += f" to {a.output}"
    _stderr(summary)
    if pages:
        _stderr(f"wrote {len(pages)} {'page' if len(pages) == 1 else 'pages'} to {a.html}")
    for note in unwritten:
        _stderr(f"rnago: the page could not be written ({note})")
    return 1 if failed or unwritten else 0


def setup(a):
    from .resources import locations, record, setup_dir
    if not str(a.dir).strip():
        raise ValueError("--dir must not be empty")
    cfg_path = config_file()
    if cfg_path.is_symlink():
        raise ValueError(f"configuration file is a symbolic link: {cfg_path}")
    root = Path(a.dir).expanduser().absolute()
    setup_dir(root)
    record(locations(root), cfg_path)
    config.CFG = config.load_config()
    return doctor()


def app(a):
    from .app import run
    run(None, a.max_length)
    return 0


def main(argv=None):
    quiet()
    ap = argparse.ArgumentParser(
        prog="rnago",
        description="Local RNA secondary-structure prediction with optional lookup and Rfam family projection",
        epilog=ATTRIBUTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--version", action="version", version=f"rnago {__version__}\n{ATTRIBUTION}",
                    help="show version and attribution")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("setup", help="download models, programs and Rfam database")
    p.add_argument("--dir", default="resources", help="resource directory (default: ./resources)")
    p.set_defaults(run=setup)

    p = sub.add_parser("app", help="open the desktop window")
    p.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH,
                   help=f"model prediction limit, 10-10000 nt (default: {DEFAULT_MAX_LENGTH}; lookup allows longer)")
    p.set_defaults(run=app)

    p = sub.add_parser("predict", help="predict structures from a FASTA/CSV file (or stdin `-`)")
    p.add_argument("source", nargs="?", help="input FASTA/CSV file, or `-` for stdin")
    p.add_argument("-i", "--input", help="input FASTA/CSV file (alternative to positional source)")
    p.add_argument("-o", "--output", help="write JSON to this file (default: stdout)")
    p.add_argument("--no-family", action="store_true", help="skip Rfam family search")
    p.add_argument("--no-lookup", action="store_true", help="skip exact-match lookup")
    p.add_argument("--html", help="write one self-contained HTML page per prediction into this directory")
    p.set_defaults(run=predict)

    p = sub.add_parser("doctor", help="check the local installation")
    p.add_argument("--strict", action="store_true", help="require exact lookup and family search too")
    p.set_defaults(run=lambda a: doctor(a.strict))

    a = ap.parse_args(argv)
    if config.PROBLEM:
        raise SystemExit(f"rnago: {config.PROBLEM}")
    _stderr(ATTRIBUTION)
    try:
        return a.run(a)
    except (OSError, RuntimeError, ValueError) as e:
        raise SystemExit(f"rnago: {e}") from None


if __name__ == "__main__":
    sys.exit(main())
