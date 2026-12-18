"""Stand-in models and family search results for the tests.

The stand-ins are deterministic functions of sequence length and kind. They replace the real
models so that the steps around the models can be tested without downloads or weights.
"""
import gzip
import sys
import types

import numpy as np

from rnago import structure


def intended(L):
    """Pairs that the stand-in models favor: (position i, position j, kind).

    A stem closes the sequence. Inside it sit two pairs that cross each other, a
    two-pair helix and a pair that lies too close to its partner to be allowed.
    The last pair is held only by the family consensus.
    """
    k = min(5, (L - 6) // 2)
    out = [(i, L + 1 - i, "stem") for i in range(1, k + 1)]
    if L > 2 * k + 7:
        out += [(k + 2, L - k - 3, "cross"), (k + 4, L - k - 1, "cross")]
    if L > 2 * k + 15:
        out += [(k + 7, L - k - 6, "helix"), (k + 8, L - k - 7, "helix")]
    if L > 2 * k + 22:
        out.append((k + 10, k + 15, "consensus only"))
    used = {p for i, j, _ in out for p in (i, j)}
    # Two free positions less than four apart: a pair between them is not allowed.
    near = next((p, p + span) for span in (3, 2, 1) for p in range(1, L - span)
                if p not in used and p + span not in used)
    out.append((near[0], near[1], "too close"))
    assert max(used) <= L and len(used) == 2 * (len(out) - 1), L
    return out


def sequence(L):
    """A sequence of length L whose intended pairs are G-C pairs and whose other positions are A."""
    letters = ["A"] * L
    for i, j, _ in intended(L):
        letters[i - 1], letters[j - 1] = "G", "C"
    return "".join(letters)


WEIGHTS = {
    "RibonanzaNet-SS": {"stem": 0.92, "cross": 0.55, "helix": 0.40, "too close": 0.99, "consensus only": 0.0, "noise": 1},
    "RNAstructure": {"stem": 0.85, "cross": 0.45, "helix": 0.30, "too close": 0.99, "consensus only": 0.0, "noise": 2},
    "RNAformer": {"stem": 0.80, "cross": 0.70, "helix": 0.45, "too close": 0.99, "consensus only": 0.0, "noise": 3},
}


def matrix(seq, model):
    """A symmetric score matrix for one stand-in model."""
    L = len(seq)
    P = np.zeros((L, L), np.float32)
    w = WEIGHTS[model]
    for i, j, kind in intended(L):
        P[i - 1, j - 1] = w[kind]
    rows, cols = np.triu_indices(L, 4)
    # Every candidate pair gets a low score that varies with its position.
    P[rows, cols] += 0.01 + ((rows * 73 + cols * 151 + w["noise"]) % 97) / 97 * 0.03
    return P + P.T


class FakeBridge:
    """Stand-in for the RNAformer worker."""

    def __init__(self):
        self.closed = False

    def probs(self, seq):
        return matrix(seq, "RNAformer")

    def close(self):
        self.closed = True


FAMILY_KINDS = {
    "strong": (1e-30, 0.95),
    "medium": (1e-20, 0.7),
    "weak": (1e-15, 0.7),
    "light": (1e-15, 0.5),
    "minus strand": (1e-30, 0.95),
    "no pairs": (1e-30, 0.95),
    "ribosomal": (1e-30, 0.95),
}


def family(kind, L):
    """A family search result of the given kind, as (family or None, warning or None)."""
    if kind == "none":
        return None, None
    if kind == "failed":
        return None, "the family search failed; the prediction uses the models alone"
    if kind not in FAMILY_KINDS:
        raise ValueError(f"unknown stand-in family kind: {kind!r}")
    evalue, qcov = FAMILY_KINDS[kind]
    ribosomal = kind == "ribosomal"
    hit = {"family": "LSU_rRNA_bacteria" if ribosomal else "Example", "accession": "RF02541" if ribosomal
           else "EX00001", "evalue": evalue, "strand": "-" if kind == "minus strand" else "+",
           "qcov": qcov, "pairs": set(), "coverage": 0.0}
    # As in a real search, a hit on the minus strand comes without aligned pairs.
    if kind not in ("no pairs", "minus strand"):
        hit["pairs"] = {(i, j) for i, j, _ in intended(L) if j - i >= 4}
        hit["coverage"] = 0.9
    return hit, None


def notation_pairs(dot_bracket):
    """Strictly parse extended dot-bracket notation into a set of 1-based pairs."""
    opening = dict(structure.BRACKETS)
    closing = {c: o for o, c in structure.BRACKETS}
    stack = {o: [] for o in opening}
    pairs = set()
    for position, ch in enumerate(dot_bracket, 1):
        if ch == ".":
            continue
        if ch in opening:
            stack[ch].append(position)
        elif ch in closing:
            assert stack[closing[ch]], f"unmatched closing bracket {ch!r} at position {position}"
            pairs.add((stack[closing[ch]].pop(), position))
        else:
            raise AssertionError(f"unexpected character {ch!r} in dot-bracket notation")
    assert not any(stack.values()), "unclosed opening bracket in dot-bracket notation"
    return pairs


def fake_multimolecule(monkeypatch, *, require_local=True):
    """A `multimolecule` package whose classes supply only what construction needs."""
    class Loader:
        @staticmethod
        def from_pretrained(path, **options):
            if require_local:
                assert options.get("local_files_only") is True
            return types.SimpleNamespace(eval=lambda: types.SimpleNamespace(to=lambda device: object()))

    package = types.ModuleType("multimolecule")
    package.RnaTokenizer = Loader
    package.RibonanzaNetForSecondaryStructurePrediction = Loader
    monkeypatch.setitem(sys.modules, "multimolecule", package)


def install(monkeypatch, module, kind, tmp_path):
    """Replace the models and the family search of a core module by stand-ins."""
    for name, value in {
        "rnet_probs": lambda model, tok, seq, device: matrix(seq, "RibonanzaNet-SS"),
        "rnastructure_probs": lambda seq: matrix(seq, "RNAstructure"),
        "RnaformerBridge": FakeBridge,
        "cmscan_family": lambda seq, tmpdir, align: family(kind, len(seq)),
    }.items():
        monkeypatch.setattr(module, name, value)
    if hasattr(module, "PROBLEM"):
        monkeypatch.setattr(module, "PROBLEM", None)
    if module.__name__ == "rnago.core":
        from rnago import config as app_config
        monkeypatch.setattr(app_config, "PROBLEM", None)
    (tmp_path / "Rfam.cm").write_text("a stand-in for the Rfam database", encoding="utf-8")
    fake_multimolecule(monkeypatch, require_local=module.__name__ == "rnago.core")


def config(tmp_path, lookup=None):
    """A configuration in which every resource is present."""
    from rnago.config import Config
    return Config(rfam_cm=tmp_path / "Rfam.cm", rnet_dir=tmp_path, rnastructure_exe=tmp_path, datapath="tables",
                  lookup=lookup, rnaformer_dir=tmp_path / "rnaformer_32M", rnaformer_python="python")


KNOWN_SEQUENCE = "GGGAAACCCUUUGGGAAACCCUUU"
KNOWN_PAIRS = [(5, 18), (6, 17), (8, 16)]


def known_table(tmp_path, pairs="5-18;6-17;8-16", sequence=KNOWN_SEQUENCE):
    """A small known-structure table, as the gzip file that rnago reads. Returns its path."""
    path = tmp_path / "known-structures.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as out:
        out.write("entry,sequence,pairs,method,resolution,release_date\n"
                  f"1abc_A,{sequence},{pairs},x-ray diffraction,1.5,2020-01-01\n")
    return path
