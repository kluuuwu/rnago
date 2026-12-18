"""Sequences, base pairs and extended dot-bracket notation.

These functions do not load any model.
"""
import re

import numpy as np

MIN_LENGTH = 10
MAX_LENGTH = 10000
BRACKETS = ["()", "[]", "{}", "<>"] + [c + c.lower() for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
LETTERS = re.compile(r"[ACGUTRYSWKMBDHVNacgutryswkmbdhvn]+")   # RNA/DNA letters and IUPAC ambiguity codes


def validate_max_length(value):
    """Validate a model-prediction sequence length cap."""
    if isinstance(value, bool) or not isinstance(value, int) or not MIN_LENGTH <= value <= MAX_LENGTH:
        raise ValueError(f"max_length must be an integer between {MIN_LENGTH} and {MAX_LENGTH}")
    return value


def clean_sequence(text):
    """Strip BOM and whitespace and verify that only nucleotide letters remain."""
    if text is None:
        raise ValueError("enter an RNA sequence")
    if not isinstance(text, str):
        raise ValueError("use nucleotide letters only")
    seq = "".join(text.replace("\ufeff", "").split())
    if not seq:
        raise ValueError("enter an RNA sequence")
    if not LETTERS.fullmatch(seq):
        raise ValueError("use nucleotide letters only")
    return seq


def norm(seq):
    """Upper-case sequence with T -> U, and a boolean mask marking ambiguous bases."""
    s = str(seq).upper().replace("T", "U")
    mask = [c not in "ACGU" for c in s]
    return "".join(c if c in "ACGU" else "A" for c in s), mask


def crosses(p, q):
    """True if two pairs cross: their endpoints alternate along the sequence."""
    return (p[0] < q[0] < p[1] < q[1]) or (q[0] < p[0] < q[1] < p[1])


def decode_matching(P, t, L):
    """Pairs scoring at least t, highest first, each position paired at most once.

    Crossing pairs are allowed. Positions are 1-based with j - i >= 4.
    """
    sub = P[:L, :L]
    idx = np.argwhere(np.triu(sub >= t, k=4))
    if len(idx) == 0:
        return set()
    vals = sub[idx[:, 0], idx[:, 1]]
    occ = np.zeros(L, dtype=bool)
    out = set()
    for k in np.argsort(-vals, kind="stable"):
        i, j = int(idx[k, 0]), int(idx[k, 1])
        if occ[i] or occ[j]:
            continue
        out.add((i + 1, j + 1))
        occ[i] = occ[j] = True
    return out


def add_helices(pairs, P, t):
    """Add contiguous stacks of at least two free pairs all scoring at least t."""
    used = {x for p in pairs for x in p}
    out = set(pairs)
    idx = np.argwhere(np.triu(P >= t, k=4))
    vals = P[idx[:, 0], idx[:, 1]]
    for k in np.argsort(-vals, kind="stable"):
        i, j = int(idx[k, 0]), int(idx[k, 1])
        h = []
        a, b = i, j
        while b - a >= 4 and P[a, b] >= t:
            if (a + 1) in used or (b + 1) in used:
                break
            h.append((a + 1, b + 1))
            a += 1
            b -= 1
        if len(h) >= 2:
            for q in h:
                out.add(q)
                used.update(q)
    return out


def cross_only(ps):
    """Pairs in `ps` that cross at least one other pair in `ps`."""
    items = ps if isinstance(ps, (set, list, tuple)) else list(ps)
    return {p for p in items if any(crosses(p, q) for q in items)}


def to_db(pairs, L):
    """Extended dot-bracket; crossing layers get (), [], {}, <>, Aa, Bb, ..."""
    layers = [[] for _ in BRACKETS]
    used = set()
    db = ["."] * L
    for p in sorted(pairs):
        i, j = p
        if not 1 <= i < j <= L:
            raise ValueError(f"pair {p} lies outside sequence of length {L}")
        if i in used or j in used:
            raise ValueError(f"position appears in more than one pair: {p}")
        used.update(p)
        for c, layer in enumerate(layers):
            if not any(crosses(p, q) for q in layer):
                layer.append(p)
                db[i - 1], db[j - 1] = BRACKETS[c][0], BRACKETS[c][1]
                break
        else:
            raise ValueError("structure needs more bracket layers than available")
    return "".join(db)
