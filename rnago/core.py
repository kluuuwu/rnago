"""rnago: local RNA secondary-structure prediction with optional lookup and Rfam family projection.

Each sequence is assigned to one tier:
- K: exact sequence match in the local known-structure table, before model inference.
- N: no Rfam family match, at most 512 nt.
- F: Rfam family match, at most 512 nt. Model scores blend with conserved pairs when available.
- L: longer than 512 nt. Scored in overlapping windows; only ribosomal RNA families project pairs.

For each sequence or window up to 490 nt, pair scores combine 0.6 RibonanzaNet-SS and
0.4 RNAformer. Longer sequences or windows (491-512 nt) combine 0.9 RibonanzaNet-SS and
0.1 RNAstructure.
"""

import csv
import gzip
import math
import os
import re
import subprocess
import tempfile
import threading
import zlib
from pathlib import Path

import numpy as np

from . import __version__, config, quiet
from .experts import RnaformerBridge, rnet_probs, rnastructure_probs
from .structure import (BRACKETS, MAX_LENGTH, MIN_LENGTH, add_helices, clean_sequence, cross_only,
                        crosses, decode_matching, norm, to_db, validate_max_length)

WINDOW = 512          # longest sequence scored in full; length of a window in tier L
STRIDE = 256          # distance between the starts of consecutive windows
RNAFORMER_MAX = 490   # longest sequence accepted by the RNAformer implementation
MIX_V2 = (0.6, 0.4)   # weights of RibonanzaNet-SS and RNAformer
MIX_V1 = (0.9, 0.1)   # weights of RibonanzaNet-SS and RNAstructure
MODELS = {"v2": ["RibonanzaNet-SS", "RNAformer"], "v1": ["RibonanzaNet-SS", "RNAstructure"]}
PAIR_THRESHOLD = 0.5  # primary matching threshold
HELIX_THRESHOLD = 0.3  # helix-extension threshold
CM_TIMEOUT = 1800
RRNA = re.compile(r"^(LSU|SSU)_rRNA_")  # families whose conserved pairs are used for long RNAs
WARN_NO_RFAM = "Rfam database not configured; family search is off"
WARN_NO_LOOKUP = "table of known structures not found; exact matches are not recognized"

CANON = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")}
PAIR_OK = np.array(sorted(a + b for a, b in CANON))

# Consensus blend weight by E-value band (<=1e-20, <=1e-12, >1e-12) and qcov (>=0.9, >=0.6, <0.6).
_F2_WEIGHTS = (
    (0.6, 0.5, 0.4),
    (0.6, 0.4, 0.2),
    (0.4, 0.4, 0.5),
)


def f2_weight(evalue, qcov):
    """Weight of the Rfam consensus for a hit with this E-value and query coverage."""
    return _F2_WEIGHTS[(evalue > 1e-20) + (evalue > 1e-12)][(qcov < 0.9) + (qcov < 0.6)]


def load_known(path):
    """Load the known-structure table (gzipped CSV), keyed by sequence."""
    table = {}
    try:
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            required = {"entry", "sequence", "pairs", "method", "resolution", "release_date"}
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise ValueError(f"the table of known structures {path} cannot be read: missing required columns")
            for row in reader:
                if None in row:
                    raise ValueError(f"extra column in row for entry {row.get('entry')!r}")
                seq = row["sequence"]
                entry = row["entry"]
                fields = (seq, entry, row["pairs"], row["method"], row["resolution"], row["release_date"])
                if not all(isinstance(v, str) for v in fields) or not entry or not seq:
                    raise ValueError(f"incomplete row for entry {entry!r}")
                pairs = set()
                for part in row["pairs"].split(";"):
                    if not part:
                        continue
                    try:
                        a, b = map(int, part.split("-"))
                    except ValueError as e:
                        raise ValueError(f"malformed pair {part!r} in entry {entry}") from e
                    if not 1 <= a < b <= len(seq):
                        raise ValueError(
                            f"the table of known structures has a pair outside its sequence (entry {entry})")
                    pairs.add((a, b))
                if seq in table:
                    raise ValueError(f"duplicate lookup sequence: {entry}")
                table[seq] = {"pairs": pairs, "entry": entry, "method": row["method"],
                              "resolution": row["resolution"], "released": row["release_date"]}
    except (OSError, UnicodeDecodeError, KeyError, AttributeError, EOFError, zlib.error, csv.Error) as e:
        raise ValueError(f"the table of known structures {path} cannot be read: {e}") from e
    return table


def windows(L):
    """Start and end offsets of the windows that cover a sequence of length L."""
    out = []
    for start in range(0, L, STRIDE):
        end = min(L, start + WINDOW)
        out.append((start, end))
        if end == L:
            break
    return out


def mixture(length):
    """Name of the mixture used for a sequence or window of this length."""
    return "v2" if length <= RNAFORMER_MAX else "v1"


def parse_sto(path, query_id, query):
    """Project SS_cons onto the query. Returns (pairs, aln_cov, ok)."""
    aseq = ss = ""
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("#=GC"):
            f = line.split(None, 2)
            if len(f) == 3 and f[0] == "#=GC" and f[1] == "SS_cons":
                ss += f[2].strip()
        elif line and not line.startswith("#") and not line.startswith("//"):
            f = line.split()
            if len(f) >= 2 and f[0] == query_id:
                aseq += f[1]
    if not aseq or len(aseq) != len(ss):
        return set(), 0.0, False
    pos = 0
    col = []
    for ch in aseq:
        if ch in "-.~":
            col.append(None)
        else:
            pos += 1
            col.append(pos)
    if pos != len(query):
        return set(), 0.0, False
    stacks = {o: [] for o in "([{<"}
    close = {")": "(", "]": "[", "}": "{", ">": "<"}
    pairs = set()
    for c, ch in enumerate(ss):
        if ch in stacks:
            stacks[ch].append(c)
        elif ch in close and stacks[close[ch]]:
            i, j = col[stacks[close[ch]].pop()], col[c]
            if i and j and j - i >= 4 and (query[i - 1], query[j - 1]) in CANON:
                pairs.add((i, j))
    return pairs, pos / len(col), True


def cmscan_family(seq, tmpdir, align=True):
    """Best Rfam hit (lowest E-value) and, on the plus strand when align or rRNA, its projection.
    Returns (family_or_None, warning_or_None); never raises."""
    if not seq:
        return None, None
    out = None
    try:
        cfg = config.CFG
        env = cfg.program_env()
        fa = Path(tmpdir) / "q.fa"
        fa.write_text(f">q\n{seq}\n", encoding="utf-8")
        tbl = Path(tmpdir) / "q.tbl"
        r = subprocess.run(["cmscan", "--rfam", "--cut_ga", "--nohmmonly", "-o", os.devnull,
                            "--tblout", str(tbl), str(cfg.rfam_cm), str(fa)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=CM_TIMEOUT, env=env)
        if r.returncode != 0 or not tbl.exists():
            return None, "the family search failed; the prediction uses the models alone"
        best = None
        for line in tbl.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("#") or not line.strip():
                continue
            f = line.split()
            if len(f) >= 17:
                try:
                    ev, a, b = float(f[15]), int(f[7]), int(f[8])
                except ValueError:
                    continue
                if math.isfinite(ev) and (best is None or ev < best[0]):
                    best = (ev, f[0], f[1], f[9], a, b)
        if not best:
            return None, None
        ev, fam, acc, strand, a, b = best
        out = {"family": fam, "accession": acc, "evalue": ev, "strand": strand,
               "qcov": (abs(b - a) + 1) / len(seq), "pairs": set(), "coverage": 0.0}
        # Long RNAs outside the supported ribosomal families receive the family name only.
        if strand != "+" or not (align or RRNA.match(fam)):
            return out, None
        cm = Path(tmpdir) / "fam.cm"
        with cm.open("w", encoding="utf-8") as fh:
            rf = subprocess.run(["cmfetch", str(cfg.rfam_cm), fam if acc == "-" else acc], stdout=fh,
                                stderr=subprocess.PIPE, timeout=300, env=env)
        if rf.returncode != 0:
            return out, "the family match could not be aligned; the family is reported, its pairs are not used"
        sto = Path(tmpdir) / "q.sto"
        ra = subprocess.run(["cmalign", "-o", str(sto), str(cm), str(fa)],
                            capture_output=True, text=True, encoding="utf-8", errors="replace",
                            timeout=CM_TIMEOUT if len(seq) <= WINDOW else 10800, env=env)
        if ra.returncode != 0 or not sto.exists():
            return out, "the family match could not be aligned; the family is reported, its pairs are not used"
        pairs, cov, ok = parse_sto(sto, "q", seq)
        if not ok:
            return out, "the family alignment did not map onto the sequence; the family is reported, its pairs are not used"
        out.update(pairs=pairs, coverage=cov)
        return out, None
    except (subprocess.TimeoutExpired, OSError, ValueError, IndexError) as e:
        if out:
            return out, f"the family alignment failed ({type(e).__name__}); family pairs were not used"
        return None, f"the family search could not be completed ({type(e).__name__}); the prediction uses the models alone"


class RnaGo:
    """Look up known structures locally and load each model only when needed."""

    def __init__(self):
        if config.PROBLEM:
            raise ValueError(config.PROBLEM)
        cfg = config.CFG
        self._lock = threading.Lock()
        self.rnet = self.tok = self.device = self.rnaformer = None
        self.closed = False
        self._no_lookup = not cfg.lookup or not Path(cfg.lookup).is_file()
        self.known = {} if self._no_lookup else load_known(cfg.lookup)
        self.init_warnings = []
        if not cfg.rfam_cm or not Path(cfg.rfam_cm).is_file():
            self.init_warnings.append(WARN_NO_RFAM)
        if self._no_lookup:
            self.init_warnings.append(WARN_NO_LOOKUP)

    def _load_model(self):
        cfg = config.CFG
        missing = cfg.missing()
        if missing:
            raise RuntimeError("run `rnago setup`; missing " + ", ".join("RNAGO_" + k.upper() for k in missing))
        if not Path(cfg.rnet_dir).is_dir():
            raise RuntimeError(f"missing local model directory {cfg.rnet_dir}; run `rnago setup`")
        quiet()
        import torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # Disable remote resolution and telemetry before importing the model library.
        os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        from multimolecule import RnaTokenizer, RibonanzaNetForSecondaryStructurePrediction
        mp = str(cfg.rnet_dir)
        self.tok = RnaTokenizer.from_pretrained(mp, local_files_only=True)
        self.rnet = RibonanzaNetForSecondaryStructurePrediction.from_pretrained(
            mp, local_files_only=True).eval().to(self.device)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        """Stop the RNAformer worker process."""
        with self._lock:
            bridge = None if self.closed else self.rnaformer
            self.closed = True
            self.rnet = self.tok = None
        if bridge is not None:
            bridge.close()

    def probs(self, seq, mask, warnings):
        """Pair scores for one sequence or window of at most 512 nt."""
        L = len(seq)
        with self._lock:
            if self.closed:
                raise RuntimeError("the predictor is closed")
            if self.rnet is None:
                self._load_model()
            rnet, tok, device = self.rnet, self.tok, self.device
        rn = rnet_probs(rnet, tok, seq, device)
        w_rnet, w_other = MIX_V2
        if L > RNAFORMER_MAX:
            rs = rnastructure_probs(seq)
            w_rnet, w_other = MIX_V1
            note = f"longer than {RNAFORMER_MAX} nt, so RNAstructure replaces RNAformer"
            if note not in warnings:
                warnings.append(note)
        else:
            with self._lock:
                if self.closed:
                    raise RuntimeError("the predictor is closed")
                bridge = self.rnaformer
                if bridge is None:
                    bridge = self.rnaformer = RnaformerBridge()
            try:
                rs = bridge.probs(seq)
            except BaseException:
                with self._lock:
                    if self.rnaformer is bridge:
                        self.rnaformer = None
                try:
                    bridge.close()
                except OSError:
                    pass
                raise
        if rs.ndim != 2 or rn.ndim != 2 or min(rs.shape) < L or min(rn.shape) < L:
            raise ValueError(f"expert matrix shorter than sequence ({rs.shape}, {rn.shape} < {L})")
        rn_sub, rs_sub = rn[:L, :L], rs[:L, :L]
        if not (np.isfinite(rn_sub).all() and np.isfinite(rs_sub).all()):
            raise ValueError("expert matrix contains non-finite scores")
        letters = np.array(list(seq))
        keep = (np.isin(np.char.add(letters[:, None], letters[None, :]), PAIR_OK)
                & np.triu(np.ones((L, L), dtype=bool), k=4))
        m = np.array(mask[:L], dtype=bool)
        keep &= ~m[:, None] & ~m[None, :]  # ambiguous positions never pair
        return np.where(keep, w_rnet * rn_sub + w_other * rs_sub, 0.0)

    def long_probs(self, seq, mask, warnings):
        """Pair scores for a sequence longer than 512 nt, averaged over shared windows."""
        assert WINDOW == 2 * STRIDE
        L = len(seq)
        acc = np.zeros((L, L), dtype=np.float32)
        for start, end in windows(L):
            P = self.probs(seq[start:end], mask[start:end], warnings)
            acc[start:end, start:end] += P
            if start:
                acc[start:start + STRIDE, start:start + STRIDE] *= 0.5
        return acc

    def predict(self, seq, use_family=True, use_lookup=True, *, max_length=MAX_LENGTH):
        """Predict the secondary structure of one sequence. Returns a record dict."""
        if self.closed:
            raise RuntimeError("the predictor is closed")
        limit = validate_max_length(max_length)
        seq = clean_sequence(seq)
        s, mask = norm(seq)
        L = len(s)
        if L < MIN_LENGTH:
            raise ValueError(f"sequence shorter than {MIN_LENGTH}")
        warnings = []
        known = None
        if any(mask):
            note = f"{sum(mask)} ambiguous positions treated as unpaired"
            if use_lookup:
                note += "; an exact match is not looked up"
            warnings.append(note)
        elif use_lookup:
            known = self.known.get(s)
        if known is not None:
            return self.known_record(s, known, warnings)
        if L > limit:
            raise ValueError(f"the sequence has {L} nucleotides; the limit is {limit}")
        with self._lock:
            if self.closed:
                raise RuntimeError("the predictor is closed")
            if self.rnet is None:
                self._load_model()
        family = None
        cfg = config.CFG
        has_rfam = bool(cfg.rfam_cm and Path(cfg.rfam_cm).is_file())
        if use_family and has_rfam:
            with tempfile.TemporaryDirectory(prefix="rnago_cm_") as td:
                family, fw = cmscan_family(s, td, align=L <= WINDOW)
            if fw:
                warnings.append(fw)
        n_windows = None
        consensus = set()
        w_used = None
        if L > WINDOW:
            tier = "L"
            P = self.long_probs(s, mask, warnings)
            warnings.append("long RNA: model scores are limited to pairs within a shared window")
            ws = windows(L)
            n_windows = len(ws)
            models = list(dict.fromkeys(name for start, end in ws for name in MODELS[mixture(end - start)]))
        else:
            tier = "F" if family else "N"
            P = self.probs(s, mask, warnings)
            models = list(MODELS[mixture(L)])
        if family:
            # Outside LSU/SSU rRNAs, long-RNA family projection was inconsistent.
            if tier == "L" and not RRNA.match(family["family"]):
                warnings.append("long RNA: the family match is reported, but its pairs are used only for ribosomal RNA families")
            elif family["strand"] != "+":
                if family["strand"] == "-":
                    warnings.append("the Rfam match lies on the reverse strand: the family is reported, its pairs are not used")
            else:
                consensus = {p for p in family["pairs"] if not mask[p[0] - 1] and not mask[p[1] - 1]}
                if consensus:
                    w_used = f2_weight(family["evalue"], family["qcov"])
                    P *= 1 - w_used
                    for i, j in consensus:
                        P[i - 1, j - 1] += w_used
        pairs = add_helices(decode_matching(P, PAIR_THRESHOLD, L), P, HELIX_THRESHOLD)
        init_notes = []
        if use_family and not has_rfam:
            init_notes.append(WARN_NO_RFAM)
        if use_lookup and self._no_lookup:
            init_notes.append(WARN_NO_LOOKUP)
        return self._record(
            s, pairs, tier=tier, family=family, w=w_used, consensus=consensus,
            models=models, n_windows=n_windows, warnings=init_notes + warnings,
        )

    def known_record(self, s, known, warnings):
        """Record for an exact match in the known-structure table."""
        warnings = list(warnings)
        pairs = known["pairs"]
        shown, seen, hidden = [], set(), 0
        for a, b in sorted(pairs):
            if a in seen or b in seen:
                hidden += 1
            else:
                seen.update((a, b))
                shown.append((a, b))
        if hidden:
            warnings.append(f"Structure and dot-bracket omit {hidden} of {len(pairs)} pairs that share a nucleotide. "
                            "Arcs and pair list include every pair.")
        return self._record(
            s, pairs, tier="K", shown=shown if hidden else None,
            known={name: known[name] for name in ("entry", "method", "resolution", "released")},
            warnings=warnings,
        )

    def _record(self, s, pairs, *, tier, family=None, w=None, consensus=(), models=(),
                n_windows=None, shown=None, known=None, warnings=()):
        L = len(s)
        notes = list(warnings)
        display = pairs if shown is None else shown
        try:
            dot_bracket = to_db(display, L)
        except ValueError:
            layers = [[] for _ in BRACKETS]
            placed = []
            for p in sorted(display):
                for layer in layers:
                    if not any(crosses(p, q) for q in layer):
                        layer.append(p)
                        placed.append(p)
                        break
            shown = placed
            dot_bracket = to_db(placed, L)
            omitted = len(display) - len(placed)
            notes.append(f"Structure and dot-bracket omit {omitted} of {len(pairs)} pairs that exceed "
                         "the bracket layer limit. Arcs and pair list include every pair.")
        rec = {
            **({"display_pairs": shown} if shown is not None else {}),
            "sequence": s,
            "length": L,
            "structure": dot_bracket,
            "pairs": sorted(pairs),
            "pseudoknot_pairs": sorted(cross_only(pairs)),
            "consensus_pairs": sorted(set(pairs) & set(consensus)),
            "tier": tier,
            "family": None if not family else {
                "name": family["family"], "accession": family["accession"], "evalue": family["evalue"],
                "strand": family["strand"], "qcov": family["qcov"], "alignment_coverage": family["coverage"],
                "blend_weight": w,
            },
            "known_structure": known,
            "models": list(models),
            "windows": None if not n_windows else {"length": WINDOW, "stride": STRIDE, "count": n_windows},
            "warnings": notes,
            "version": __version__,
        }
        return rec
