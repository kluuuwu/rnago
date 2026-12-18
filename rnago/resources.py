"""Downloads the models, programs and Rfam database that rnago needs.

    rnago setup [--dir DIR]

Each file comes from the official source of its publisher and is checked against the
size and SHA-256 digest recorded here (matching the evaluation digests for
RibonanzaNet-SS, RNAformer and Rfam, and verified Bioconda builds for external
programs). THIRD_PARTY.md lists the components and their licenses.
"""
import errno
import gzip
import hashlib
import http.client
import json
import os
import platform
import shlex
import shutil
import stat
import subprocess
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import zstandard

from .config import RFAM_INDEX_SUFFIXES, program_env as _program_env


class SetupError(RuntimeError):
    """A problem that setup cannot solve by itself; the message says what to do."""


@dataclass(frozen=True)
class Item:
    """A file: its URL (empty for derived files), byte size and SHA-256 digest."""
    url: str
    size: int
    sha256: str


MODEL = "https://huggingface.co/multimolecule/ribonanzanet-ss/resolve/2138cc88793d0cf1601dbd336c9682ee52fcf55c/"
RNAFORMER_CODE = "https://github.com/automl/RNAformer/archive/196e7dea01e5446cfbcb9e9b594cd10a8b537372.tar.gz"
RNAFORMER_FILES = "https://ml.informatik.uni-freiburg.de/research-artifacts/RNAformer/models/"
CONDA = "https://conda.anaconda.org/{}/{}"

RNET = {                                          # kept below <root>/ribonanzanet-ss
    "config.json": Item(MODEL + "config.json", 1041,
                        "7b364b2b069c37697c84abbf6f360ebb0db1c9843555aba2d290ed8f47a52bd3"),
    "model.safetensors": Item(MODEL + "model.safetensors", 45283652,
                              "52a303acabd210b21b743b332be5f45bec9ef41b8932494f35bd5a2ecedd72cb"),
    "tokenizer_config.json": Item(MODEL + "tokenizer_config.json", 1470,
                                  "a24dcb1791884b7227e37b14369a865c9885d2ec3d26819bc1be7bae846f12e8"),
    "vocab.txt": Item(MODEL + "vocab.txt", 81,
                      "f55f023afd2901f57ba508105ef48a699afc609b927812dc8f687df42a1ee5f1"),
    "README.md": Item(MODEL + "README.md", 31719,
                      "59309e82a838f059042a141ec2953a4d6bc8d5bcfb64f2a3ae10e00cd92c7142"),
}
RNAFORMER = {                                     # kept below <root>/RNAformer
    "source": Item(RNAFORMER_CODE, 28593, "d7e70612278949266da02c5e85cbe7cd5a24494057f43de77f4ffa7f6a8bed99"),
    "models/RNAformer_32M_state_dict_bprna.pth": Item(
        RNAFORMER_FILES + "RNAformer_32M_state_dict_bprna.pth", 63501297,
        "b2775613e9addafe30d17f7152dc985e8381826842d5d5056030006adfad6769"),
    "models/RNAformer_32M_config_bprna.yml": Item(
        RNAFORMER_FILES + "RNAformer_32M_config_bprna.yml", 491,
        "2af84e2caed3a784c5e45101be0a04c37c94f4605d3d3e3ed82a18c4d2948054"),
}
RFAM = Item("https://ftp.ebi.ac.uk/pub/databases/Rfam/15.1/Rfam.cm.gz", 45753387,
            "e2e636e9ce138dae506769aa74d067ce35466e94002818cfe125ea2a3cab8168")
DATABASE = Item("", 329357891, "1378dd5927b4991d32956920f7b7bb1906bd04428b44ec6b2d8ae7c4895fba6d")
DATABASE_INDEX = tuple("Rfam.cm" + suffix for suffix in RFAM_INDEX_SUFFIXES)   # written by cmpress
PACKAGES = {                                      # conda packages for each supported system
    ("Darwin", "arm64"): {
        "rnastructure": Item(CONDA.format("bioconda", "osx-arm64/rnastructure-6.6-h56a6eee_0.conda"), 13118018,
                             "8a2904c4b9e16854a2aac3c6f3e510c844685f8cf330601e986d12f7d97dadc8"),
        "infernal": Item(CONDA.format("bioconda", "osx-arm64/infernal-1.1.5-pl5321hd34ca47_4.tar.bz2"), 9701426,
                         "35fcd13e09c9dbdf365a778dde516f23f734ef0dfab27849004618c5325e7b30"),
    },
    ("Linux", "x86_64"): {
        "rnastructure": Item(CONDA.format("bioconda", "linux-64/rnastructure-6.6-hde5307d_0.conda"), 298747406,
                             "766efdda8cb0758571da8a70292a72f39744bee7231788fd874deba4c119f4c8"),
        "infernal": Item(CONDA.format("bioconda", "linux-64/infernal-1.1.5-pl5321h7b50bb2_4.tar.bz2"), 3904151,
                         "1e62b1fc98a41b7c1c8b13c900e852679e36799dc2ac4f04de1bcfbd1b3a23ef"),
        "libstdcxx": Item(CONDA.format("conda-forge", "linux-64/libstdcxx-14.4.0-h934c35e_8.conda"), 5752044,
                          "c72b528b5e2a4ee041d6acd5377926f9c2eed2dc583f1bdbb69f389351d4d22d"),
        "libgcc": Item(CONDA.format("conda-forge", "linux-64/libgcc-14.4.0-hecc6394_8.conda"), 1043855,
                       "b189a4f7dd003385208989f49a81ffe94b38c3aec91f7c51b1cc9b3cd1025907"),
    },
}
CONTENTS = {
    "rnastructure": {"bin/partition": "rnastructure/bin/partition",
                     "bin/ProbabilityPlot": "rnastructure/bin/ProbabilityPlot",
                     "share/rnastructure/data_tables": "rnastructure/data_tables"},
    "infernal": {f"bin/{tool}": f"infernal/bin/{tool}" for tool in ("cmscan", "cmalign", "cmfetch", "cmpress")},
    "libstdcxx": {"lib": "lib"},
    "libgcc": {"lib": "lib"},
}
SOURCE = {"LICENSE": "LICENSE", "RNAformer": "RNAformer"}
_LOCAL_FS_ERRNOS = {errno.EACCES, errno.EPERM, errno.ENOSPC, errno.EROFS, errno.EISDIR, errno.ENOTDIR}


def digest(path):
    """SHA-256 hex digest of a file."""
    with Path(path).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def correct(path, item):
    """True if `path` is a regular file matching `item.size` and `item.sha256`."""
    path = Path(path)
    try:
        st = path.lstat()
        return stat.S_ISREG(st.st_mode) and st.st_size == item.size and digest(path) == item.sha256
    except OSError:
        return False


def _is_safe_rel(path):
    if "\x00" in str(path):
        return False
    p = Path(path)
    return bool(p.parts) and not p.is_absolute() and ".." not in p.parts


def _path(root, name):
    """Reject links in directory components before reading or writing below root."""
    root, name = Path(root), Path(name)
    if not _is_safe_rel(name):
        raise SetupError(f"invalid resource path: {name}")
    parent = root
    for part in (".", *name.parts[:-1]):
        parent /= part
        if parent.is_symlink():
            raise SetupError(f"resource directory is a symbolic link: {parent}")
    return root / name


@contextmanager
def _atomic(path, *, allow_parent_symlink=False):
    """Publish only a successful write, on the destination filesystem."""
    path = Path(path)
    if not allow_parent_symlink and path.parent.is_symlink():
        raise SetupError(f"resource directory is a symbolic link: {path.parent}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".setup-", dir=path.parent) as work:
        part = Path(work) / path.name
        yield part
        part.replace(path)


class _Mismatch(SetupError):
    """Transient digest/size mismatch from an upstream mirror, safe to retry."""


_DEFAULT_URLOPEN = urllib.request.urlopen


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        new_scheme = urllib.parse.urlsplit(resolved).scheme.lower()
        old_scheme = urllib.parse.urlsplit(req.full_url).scheme.lower()
        if new_scheme not in ("https", "http") or (old_scheme == "https" and new_scheme != "https"):
            if fp is not None:
                fp.close()
            raise SetupError(f"unsupported redirect URL: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, resolved)


_HTTP_OPENER = urllib.request.build_opener(
    urllib.request.HTTPHandler, urllib.request.HTTPSHandler, _SafeRedirectHandler
)


def _fetch_into(item, target):
    if urllib.parse.urlsplit(item.url).scheme.lower() not in ("https", "http"):
        raise SetupError(f"unsupported download URL: {item.url}")
    request = urllib.request.Request(item.url, headers={"User-Agent": "rnago"})
    remaining = item.size + 1 if item.size >= 0 else None
    opener = _HTTP_OPENER.open if urllib.request.urlopen is _DEFAULT_URLOPEN else urllib.request.urlopen
    with opener(request, timeout=60) as response, target.open("wb") as out:
        while remaining is None or remaining > 0:
            chunk = response.read(1 << 20 if remaining is None else min(1 << 20, remaining))
            if not chunk:
                break
            out.write(chunk)
            if remaining is not None:
                remaining -= len(chunk)


def fetch(item, path):
    """Copy the file at `item.url` to `path`, removing partial copies on failure."""
    with _atomic(Path(path)) as part:
        _fetch_into(item, part)


def download(path, item, get=fetch):
    """Ensure `path` holds `item`, retrying transient network failures."""
    path = Path(path)
    _path(path.parent, path.name)
    if not path.is_symlink() and path.is_dir():
        raise SetupError(f"resource path is a directory: {path}")
    if correct(path, item):
        return False
    for attempt in range(4):
        try:
            with _atomic(path) as part:
                if get is fetch:
                    _fetch_into(item, part)
                else:
                    get(item, part)
                if not correct(part, item):
                    raise _Mismatch(f"{item.url} did not provide the expected file (SHA-256 {item.sha256})")
            return True
        except (ValueError, UnicodeError) as e:
            raise SetupError(f"could not download {item.url}: {e}") from e
        except (OSError, http.client.HTTPException, _Mismatch) as e:
            if isinstance(e, urllib.error.HTTPError):
                e.close()
            permanent_http = isinstance(e, urllib.error.HTTPError) and e.code < 500 and e.code not in (408, 429)
            local_fs = isinstance(e, OSError) and not isinstance(e, urllib.error.URLError) and e.errno in _LOCAL_FS_ERRNOS
            if permanent_http or local_fs or attempt == 3:
                if isinstance(e, SetupError):
                    raise
                raise SetupError(f"could not download {item.url}: {e}") from e
            time.sleep(3 * (attempt + 1))


def unpack(archive, contents, root, strip=0):
    """Extract members named in `contents` from an open tar archive into `root`."""
    root = Path(root)
    files = {}
    try:
        for member in archive:
            parts = Path(member.name).parts
            if "\x00" in member.name or member.name.startswith("/") or ".." in parts or len(parts) <= strip:
                continue
            name = "/".join(parts[strip:])
            for source, target in contents.items():
                if name != source and not name.startswith(source + "/"):
                    continue
                relative = Path(target) / name[len(source):].lstrip("/")
                path = _path(root, relative)
                if member.isdir():
                    if path.is_symlink():
                        raise SetupError(f"resource directory is a symbolic link: {path}")
                    path.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    with _atomic(path) as part:
                        with archive.extractfile(member) as data, part.open("wb") as out:
                            shutil.copyfileobj(data, out, 1 << 20)
                        part.chmod(0o755 if path.parent.name == "bin" else ((member.mode & 0o755) | 0o600))
                        files[relative.as_posix()] = digest(part)
                elif member.issym() and _is_safe_rel(member.linkname) and path.parent.name != "bin":
                    with _atomic(path) as part:
                        part.symlink_to(member.linkname)
                    files[relative.as_posix()] = "link:" + member.linkname
                break
    except SetupError:
        raise
    except (tarfile.TarError, zstandard.ZstdError, EOFError, zlib.error, OSError) as e:
        raise SetupError(f"could not extract archive into {root}: {e}") from e
    return files


@contextmanager
def payload(package):
    """Stream the tar archive inside a conda package (.conda or .tar.bz2)."""
    package = Path(package)
    try:
        if package.name.endswith(".conda"):
            with zipfile.ZipFile(package) as archive:
                member = next((name for name in archive.namelist()
                               if name.startswith("pkg-") and name.endswith(".tar.zst")), None)
                if member is None:
                    raise SetupError(f"conda package {package.name} has no pkg-* payload")
                with (archive.open(member) as data,
                      zstandard.ZstdDecompressor().stream_reader(data) as plain,
                      tarfile.open(fileobj=plain, mode="r|") as tar):
                    yield tar
        else:
            with tarfile.open(package, mode="r|bz2") as tar:
                yield tar
    except SetupError:
        raise
    except (zipfile.BadZipFile, tarfile.TarError, zstandard.ZstdError, EOFError, zlib.error, OSError) as e:
        raise SetupError(f"could not read package {package.name}: {e}") from e


def program_env(root):
    """Environment for running programs installed in `root`."""
    root = Path(root)
    return _program_env(root / "infernal/bin", root / "lib" if platform.system() == "Linux" else None)


class Setup:
    """Tracks completed setup steps in `<root>/sources.json` so reruns resume cleanly."""

    def __init__(self, root, say):
        self.root, self.say = Path(root), say
        self.file = _path(self.root, "sources.json")
        try:
            self.done = (json.loads(self.file.read_text(encoding="utf-8"))
                         if not self.file.is_symlink() and self.file.is_file() else {})
        except (OSError, ValueError):
            self.done = {}
        if not isinstance(self.done, dict):
            self.done = {}

    def finished(self, name, items):
        return self.done.get(name) == {key: item.sha256 for key, item in items.items()}

    def complete(self, name, items):
        self.done[name] = {key: item.sha256 for key, item in items.items()}
        with _atomic(self.file) as part:
            part.write_text(json.dumps(self.done, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    def intact(self, name, required=()):
        """Check extracted files and generated indexes against the last successful installation."""
        files = self.done.get(name + "_files")
        if not isinstance(files, dict) or not files or not set(required).issubset(files):
            return False
        root_resolved = self.root.resolve()
        for relative, expected in files.items():
            if not isinstance(relative, str) or not isinstance(expected, str) or not _is_safe_rel(relative):
                return False
            path = _path(self.root, relative)
            try:
                if path.is_symlink():
                    if (path.parent.name == "bin" or not expected.startswith("link:")
                            or not _is_safe_rel(expected[5:]) or expected != "link:" + os.readlink(path)
                            or not path.is_file() or not path.resolve().is_relative_to(root_resolved)):
                        return False
                elif (expected.startswith("link:") or not path.is_file() or digest(path) != expected
                        or (path.parent.name == "bin" and not os.access(path, os.X_OK))):
                    return False
            except (OSError, RuntimeError):
                return False
        return True

    def run(self, name, label, items, action, intact):
        if self.finished(name, items) and intact():
            return self.say(f"{label}: already present")
        files = action()
        if files is not None:
            self.done[name + "_files"] = files
        if not intact():
            raise SetupError(f"{label}: expected files were not installed")
        self.complete(name, items)
        self.say(f"{label}: ready")


def setup_dir(root, get=fetch, say=print, *, require_family=False):
    """Download every component into `root` and return that directory."""
    root = Path(root)
    system = platform.system(), platform.machine()
    if system not in PACKAGES:
        raise SetupError("automatic setup supports macOS on Apple Silicon and Linux on x86_64 only. "
                         "On another system, obtain the components that THIRD_PARTY.md lists and set the "
                         "environment variables that DEVELOPMENT.md describes")
    if root.is_symlink():
        raise SetupError(f"resource directory is a symbolic link: {root}")
    root.mkdir(parents=True, exist_ok=True)
    setup = Setup(root, say)

    def temporary():
        return tempfile.TemporaryDirectory(prefix=".setup-", dir=root)

    def fetch_files(prefix, items):
        for name, item in items.items():
            download(_path(root, prefix + name), item, get)

    def files_intact(prefix, items):
        return all(correct(_path(root, prefix + name), item) for name, item in items.items())

    rf_weights = {k: v for k, v in RNAFORMER.items() if k != "source"}
    rf_required = ("RNAformer/RNAformer/model/RNAformer.py",)

    def rnaformer():
        fetch_files("RNAformer/", rf_weights)
        if setup.finished("rnaformer", RNAFORMER) and setup.intact("rnaformer", rf_required):
            return
        with temporary() as work:
            source = Path(work) / "rnaformer.tar.gz"
            download(source, RNAFORMER["source"], get)
            try:
                with tarfile.open(source, mode="r|gz") as archive:
                    files = unpack(archive, SOURCE, root / "RNAformer", strip=1)
            except SetupError:
                raise
            except (tarfile.TarError, EOFError, zlib.error, OSError) as e:
                raise SetupError(f"could not extract RNAformer source archive: {e}") from e
        return {"RNAformer/" + name: value for name, value in files.items()}

    def packages(*names):
        def action():
            files = {}
            with temporary() as work:
                for name in names:
                    item = PACKAGES[system][name]
                    archive = Path(work) / item.url.rsplit("/", 1)[-1]
                    download(archive, item, get)
                    with payload(archive) as tar:
                        files.update(unpack(tar, CONTENTS[name], root))
            return files
        return action

    def rfam():
        archive = root / "Rfam.cm.gz"
        local = (os.environ.get("RNAGO_RFAM_ARCHIVE") or "").strip()
        with temporary() as work:
            database = Path(work) / "Rfam.cm"
            if correct(root / "Rfam.cm", DATABASE):
                shutil.copyfile(root / "Rfam.cm", database)
                if not correct(database, DATABASE):
                    raise SetupError("Rfam.cm changed during copy")
            else:
                if local:
                    try:
                        source = Path(local).expanduser().resolve()
                    except (OSError, RuntimeError, ValueError) as e:
                        raise SetupError(f"RNAGO_RFAM_ARCHIVE is not usable: {e}") from e
                    if not correct(source, RFAM):
                        raise SetupError(f"RNAGO_RFAM_ARCHIVE must be Rfam.cm.gz (SHA-256 {RFAM.sha256})")
                    with _atomic(_path(archive.parent, archive.name)) as part:
                        shutil.copyfile(source, part)
                        if not correct(part, RFAM):
                            raise SetupError(f"RNAGO_RFAM_ARCHIVE changed during copy (SHA-256 {RFAM.sha256})")
                else:
                    download(archive, RFAM, get)
                try:
                    with gzip.open(archive, "rb") as data, database.open("wb") as out:
                        shutil.copyfileobj(data, out, 1 << 20)
                except (EOFError, zlib.error, OSError) as e:
                    raise SetupError(f"could not decompress Rfam.cm.gz: {e}") from e
                if not correct(database, DATABASE):
                    raise SetupError("Rfam.cm failed SHA-256 verification")
            base = root.absolute()
            try:
                run = subprocess.run([str(base / "infernal/bin/cmpress"), "Rfam.cm"], cwd=work,
                                     capture_output=True, text=True, errors="replace", timeout=600,
                                     env=program_env(base))
            except subprocess.TimeoutExpired as e:
                raise SetupError("cmpress timed out while preparing the Rfam database") from e
            if run.returncode != 0:
                detail = (run.stderr or run.stdout).strip() or f"exit status {run.returncode}"
                raise SetupError(f"cmpress could not prepare the Rfam database: {detail}")
            files = {}
            for name in DATABASE_INDEX:
                index = Path(work) / name
                if index.is_symlink() or not index.is_file() or not index.stat().st_size:
                    raise SetupError(f"cmpress did not produce {name}")
                files[name] = digest(index)
            for name in (*DATABASE_INDEX, "Rfam.cm"):
                (Path(work) / name).replace(root / name)
            return files

    rs_required = ("rnastructure/bin/partition", "rnastructure/bin/ProbabilityPlot",
                   "rnastructure/data_tables/rna.stack.dg")
    lib_required = ("lib/libstdc++.so.6", "lib/libgcc_s.so.1")
    setup.run("model", "RibonanzaNet-SS model", RNET,
              lambda: fetch_files("ribonanzanet-ss/", RNET), lambda: files_intact("ribonanzanet-ss/", RNET))
    setup.run("rnaformer", "RNAformer", RNAFORMER, rnaformer,
              lambda: files_intact("RNAformer/", rf_weights) and setup.intact("rnaformer", rf_required))
    setup.run("rnastructure", "RNAstructure 6.6", {"package": PACKAGES[system]["rnastructure"]},
              packages("rnastructure"), lambda: setup.intact("rnastructure", rs_required))
    setup.run("infernal", "Infernal 1.1.5", {"package": PACKAGES[system]["infernal"]},
              packages("infernal"), lambda: setup.intact("infernal", CONTENTS["infernal"].values()))
    if system[0] == "Linux":
        setup.run("libraries", "Linux libraries for RNAstructure",
                  {name: PACKAGES[system][name] for name in ("libstdcxx", "libgcc")},
                  packages("libstdcxx", "libgcc"), lambda: setup.intact("libraries", lib_required))
    try:
        setup.run("rfam", "Rfam 15.1", {"database": RFAM}, rfam,
                  lambda: correct(root / "Rfam.cm", DATABASE) and setup.intact("rfam", DATABASE_INDEX))
    except (SetupError, OSError) as e:
        if require_family:
            raise SetupError(f"the Rfam database could not be set up: {e}") from e
        say(f"The Rfam database could not be set up ({e}).\n"
            "rnago predicts without the family search in the meantime. To add it, download Rfam.cm.gz from\n"
            f"{RFAM.url} with a computer that the server answers, then copy it into {root} or set "
            f"RNAGO_RFAM_ARCHIVE=/path/to/Rfam.cm.gz and run `rnago setup --dir {shlex.quote(str(root))}` again.")
    return root


def locations(root):
    """Configuration entries pointing to the files that `setup_dir` placed in `root`."""
    root = Path(root).resolve()
    entries = {"rnet_dir": root / "ribonanzanet-ss", "rnaformer_dir": root / "RNAformer/models/RNAformer_32M",
               "rnastructure_exe": root / "rnastructure/bin", "datapath": str(root / "rnastructure/data_tables"),
               "rfam_cm": root / "Rfam.cm", "infernal_bin": root / "infernal/bin"}
    if platform.system() == "Linux":
        entries["library_path"] = root / "lib"
    return entries


def record(entries, file, say=print):
    """Write entries into a new configuration file without altering an existing one."""
    file = Path(file)
    if file.is_symlink():
        raise SetupError(f"configuration file is a symbolic link: {file}")
    if not file.exists():
        try:
            with _atomic(file, allow_parent_symlink=True) as part:
                part.write_text(json.dumps({key: str(value) for key, value in entries.items()}, indent=1) + "\n", encoding="utf-8")
        except OSError as e:
            raise SetupError(f"configuration file {file} cannot be written: {e}") from e
        say(f"wrote {file}")
        return {}
    if file.is_dir():
        raise SetupError(f"configuration file is a directory: {file}")
    if not file.is_file():
        raise SetupError(f"configuration file is not a regular file: {file}")
    try:
        values = json.loads(file.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as e:
        raise SetupError(f"configuration file {file} cannot be read: {e}") from e
    if not isinstance(values, dict):
        raise SetupError(f"configuration file {file} must hold a JSON object")
    missing = {key: str(value) for key, value in entries.items()
               if not isinstance(values.get(key), str) or not values[key].strip()}
    if missing:
        say(f"{file} already exists and was not changed. Add these entries to it, or set the "
            "corresponding RNAGO_<NAME> environment variables:\n" + json.dumps(missing, indent=1))
    else:
        def _differs(configured, target):
            try:
                return Path(os.path.expanduser(configured.strip())).resolve() != Path(target).resolve()
            except (OSError, RuntimeError, ValueError):
                return True
        if any(_differs(values[key], value) for key, value in entries.items()):
            say(f"{file} already exists and was not changed; it points to other locations than these downloads.")
    return missing
