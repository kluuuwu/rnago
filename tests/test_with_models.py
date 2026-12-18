"""Predictions with the real models, recorded once and compared from then on.

    python -m pytest -m resources        compares new predictions with tests/data/predictions.json
    python tests/test_with_models.py     records tests/data/predictions.json again

Both need the models, programs and Rfam database that `rnago setup` installs.
"""
import itertools
import json
import shutil
import sys
from pathlib import Path

import pytest

from rnago import config
from rnago.cli import INFERNAL_PROGRAMS, read_input
from rnago.config import RFAM_INDEX_SUFFIXES
from rnago.core import RnaGo

pytestmark = pytest.mark.resources
DATA = Path(__file__).with_name("data")


def _resources_ready():
    if config.PROBLEM:
        raise RuntimeError(config.PROBLEM)
    cfg = config.CFG
    if cfg.missing() or not (cfg.rnet_dir and cfg.rnet_dir.is_dir()):
        return False
    if not (cfg.rfam_cm and all(Path(str(cfg.rfam_cm) + s).is_file() for s in ("", *RFAM_INDEX_SUFFIXES))):
        return False
    folder = str(cfg.infernal_bin) if cfg.infernal_bin else None
    return all(shutil.which(tool, path=folder) for tool in INFERNAL_PROGRAMS)


def predictions():
    """One record for each sequence, with and without the family search."""
    with RnaGo() as model:
        for use_family, (name, sequence) in itertools.product((True, False), read_input(DATA / "sequences.fa")):
            record = model.predict(sequence, use_family=use_family, use_lookup=False)
            yield {"id": name, "family_search": use_family, "tier": record["tier"],
                   "structure": record["structure"], "family": record["family"] and record["family"]["name"]}


def recorded():
    return json.loads((DATA / "predictions.json").read_text(encoding="utf-8"))


def test_predictions_match_the_recorded_ones():
    if not _resources_ready():
        pytest.skip("the models, Rfam indexes, or Infernal programs are not installed; run `rnago setup`")
    for got, want in itertools.zip_longest(predictions(), recorded()):
        assert got is not None and want is not None
        assert got.keys() == want.keys()
        label = (got["id"], got["family_search"])
        for key in got:
            assert got[key] == want[key], (label, key)


if __name__ == "__main__":
    import resource
    if not _resources_ready():
        raise SystemExit("rnago: required models, Rfam indexes, and Infernal programs must be installed first")
    records = list(predictions())
    (DATA / "predictions.json").write_text(json.dumps(records, indent=1) + "\n", encoding="utf-8")
    largest = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss        # worker/external processes
    print(f"recorded {len(records)} predictions; peak child process RSS was "
          f"{largest // (1024 * 1024 if sys.platform == 'darwin' else 1024)} MiB")
