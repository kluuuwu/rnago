"""Locations of the models, programs and Rfam database that rnago needs.

``rnago setup`` downloads them and records the locations in ~/.config/rnago/config.json.
RNAGO_CONFIG selects another file. Environment variables take precedence over the file.
"""
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

FIELDS = ("rfam_cm", "rnet_dir", "rnaformer_dir", "rnastructure_exe", "datapath",
          "lookup", "rnaformer_python", "infernal_bin", "library_path")
DEFAULTS = {
    "lookup": Path(__file__).with_name("data") / "known_structures.csv.gz",
    "rnaformer_python": sys.executable,
}
# Needed to predict without family search; Rfam and Infernal are needed only when it is on.
REQUIRED = ("rnet_dir", "rnaformer_dir", "rnastructure_exe", "datapath", "rnaformer_python")
RFAM_INDEX_SUFFIXES = (".i1f", ".i1i", ".i1m", ".i1p")


def config_file():
    """The file that holds the resource locations: RNAGO_CONFIG, or ~/.config/rnago/config.json."""
    override = (os.environ.get("RNAGO_CONFIG") or "").strip()
    try:
        if override:
            return Path(override).expanduser()
        return Path.home() / ".config/rnago/config.json"
    except RuntimeError as e:
        raise ValueError(f"cannot determine home directory for configuration file; set RNAGO_CONFIG ({e})") from e


def program_env(infernal_bin=None, library_path=None):
    """Environment dict with optional Infernal and Linux shared-library directories prepended."""
    env = dict(os.environ)
    for variable, folder in (("PATH", infernal_bin), ("LD_LIBRARY_PATH", library_path)):
        if folder:
            env[variable] = os.pathsep.join(part for part in (str(folder), env.get(variable)) if part)
    return env


def load_config():
    """Load configuration from environment variables and the configuration file."""
    file = config_file()
    raw = {}
    exists = False
    try:
        exists = file.exists() or file.is_symlink()
        if exists:
            raw = json.loads(file.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as e:
        raise ValueError(f"the configuration file {file} cannot be read: {e}") from e
    if exists:
        if not isinstance(raw, dict):
            raise ValueError(f"the configuration file {file} cannot be read: expected a JSON object")
        unknown = sorted(set(raw) - set(FIELDS))
        if unknown:
            raise ValueError(f"unknown settings in {file}: {', '.join(unknown)}")
        for key, value in raw.items():
            if value is not None and not isinstance(value, str):
                raise ValueError(f"the configuration file {file} cannot be read: {key} must be a path, written as text")

    resolved = {}
    for key in FIELDS:
        value = (os.environ.get("RNAGO_" + key.upper()) or "").strip() or (raw.get(key) or "").strip()
        if not value:
            value = DEFAULTS.get(key)
        if not value:
            resolved[key] = None
        else:
            expanded = os.path.expanduser(str(value))
            if key == "datapath":
                resolved[key] = str(Path(expanded).absolute())
            elif key == "rnaformer_python":
                resolved[key] = expanded
            else:
                resolved[key] = Path(expanded).absolute()
    return Config(**resolved)


@dataclass(frozen=True)
class Config:
    rfam_cm: Path | None = None
    rnet_dir: Path | None = None
    rnaformer_dir: Path | None = None
    rnastructure_exe: Path | None = None
    datapath: str | None = None
    lookup: Path | None = None
    rnaformer_python: str | None = None
    infernal_bin: Path | None = None
    library_path: Path | None = None

    def missing(self):
        """Names of the resources that prediction needs and that are not configured."""
        return [key for key in REQUIRED if not getattr(self, key)]

    def program_env(self):
        """Environment for external programs (Infernal PATH and Linux LD_LIBRARY_PATH)."""
        return program_env(self.infernal_bin, self.library_path)


try:
    CFG = load_config()
    PROBLEM = None
except ValueError as e:
    CFG = Config()        # the command line reports PROBLEM instead of working with unclear settings
    PROBLEM = str(e)
