"""rnago: local RNA secondary-structure prediction with optional lookup and Rfam family projection.

    from rnago import RnaGo
    with RnaGo() as model:
        record = model.predict("GGGAAACCCUUU")

Run ``rnago setup`` once to download the models, programs and Rfam database;
``rnago doctor`` checks that they are in place.
"""
import logging
import os
import warnings

__version__ = "1.6.0"
__all__ = ["RnaGo", "__version__"]

ATTRIBUTION = "rnago uses MultiMolecule (https://multimolecule.danling.org) for RibonanzaNet-SS."


def quiet():
    """Keep third-party library loading messages out of stderr."""
    os.environ.setdefault("TQDM_DISABLE", "1")
    warnings.filterwarnings("ignore", message="output_pairwise_states")
    warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API")
    logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)


def __getattr__(name):  # avoids importing core and numpy on package import
    if name == "RnaGo":
        from .core import RnaGo
        return RnaGo
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
