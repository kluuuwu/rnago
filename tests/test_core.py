"""Tests of the prediction pipeline, with stand-in models (see fakes.py)."""
import dataclasses
import gzip
import json
import subprocess
import types
from pathlib import Path

import numpy as np
import pytest

from rnago import __getattr__ as rnago_getattr
from rnago import config as app_config, core
from rnago.config import DEFAULTS

from fakes import (KNOWN_PAIRS, KNOWN_SEQUENCE, config, intended, install,
                   known_table, matrix, notation_pairs, sequence)


def pairs_of(record):
    return {tuple(p) for p in record["pairs"]}


@pytest.fixture
def make(monkeypatch, tmp_path):
    """Build a predictor with stand-in models and the given kind of family search result."""
    def build(kind="none", known=False):
        install(monkeypatch, core, kind, tmp_path)
        monkeypatch.setattr(app_config, "CFG", config(tmp_path, known_table(tmp_path) if known else None))
        return core.RnaGo()
    return build


def test_core_pure_helpers():
    # All 9 cells of _F2_WEIGHTS and exact boundaries.
    assert core.f2_weight(1e-30, 0.95) == 0.6
    assert core.f2_weight(1e-20, 0.9) == 0.6
    assert core.f2_weight(1e-20, 0.6) == 0.5
    assert core.f2_weight(1e-20, 0.59) == 0.4
    assert core.f2_weight(1e-12, 0.9) == 0.6
    assert core.f2_weight(1e-15, 0.7) == 0.4
    assert core.f2_weight(1e-15, 0.5) == 0.2
    assert core.f2_weight(1e-5, 0.95) == 0.4
    assert core.f2_weight(1e-5, 0.7) == 0.4
    assert core.f2_weight(1e-5, 0.5) == 0.5
    assert core.mixture(10) == core.mixture(490) == "v2"
    assert core.mixture(491) == core.mixture(512) == "v1"
    assert core.windows(513) == [(0, 512), (256, 513)]
    assert core.windows(600) == [(0, 512), (256, 600)]
    for length in range(513, 1400):
        covered = np.zeros(length, bool)
        for start, end in core.windows(length):
            covered[start:end] = True
        assert covered.all()
    assert rnago_getattr("RnaGo") is core.RnaGo
    with pytest.raises(AttributeError):
        rnago_getattr("nonexistent_symbol")


def test_sequence_without_a_family_match_uses_both_neural_models(make):
    record = make().predict(sequence(60))
    assert record["tier"] == "N"
    assert record["models"] == ["RibonanzaNet-SS", "RNAformer"]
    assert record["windows"] is None and record["family"] is None
    assert "confidence" not in record and "confidence_kind" not in record and "method" not in record
    assert record["consensus_pairs"] == []
    pairs = pairs_of(record)
    assert pairs and record["pseudoknot_pairs"]
    assert all(j - i >= 4 for i, j in pairs)
    assert len(record["structure"]) == record["length"] == 60
    assert record["pairs"] == sorted(pairs)
    json.dumps(record)


def test_models_change_at_the_rnaformer_limit(make):
    model = make()
    assert model.predict(sequence(490))["models"] == ["RibonanzaNet-SS", "RNAformer"]
    record = model.predict(sequence(491))
    assert record["tier"] == "N" and record["models"] == ["RibonanzaNet-SS", "RNAstructure"]
    assert "longer than 490 nt, so RNAstructure replaces RNAformer" in record["warnings"]
    assert model.predict(sequence(512))["models"] == ["RibonanzaNet-SS", "RNAstructure"]


def test_long_sequences_are_scored_in_windows(make):
    model = make()
    record = model.predict(sequence(600))
    assert record["tier"] == "L"
    assert record["windows"] == {"length": 512, "stride": 256, "count": 2}
    assert record["models"] == ["RibonanzaNet-SS", "RNAstructure", "RNAformer"]
    assert "long RNA: model scores are limited to pairs within a shared window" in record["warnings"]
    # 747 nt gives windows of 512 and 491 nt: RNAformer is unused, and the >490 nt warning appears once.
    rec747 = model.predict(sequence(747))
    assert rec747["models"] == ["RibonanzaNet-SS", "RNAstructure"]
    assert rec747["warnings"].count("longer than 490 nt, so RNAstructure replaces RNAformer") == 1
    assert model.predict(sequence(1200))["windows"]["count"] == 4


def test_family_match_blends_the_consensus_into_the_scores(make):
    record = make("strong").predict(sequence(60))
    assert record["tier"] == "F"
    assert record["family"]["name"] == "Example" and record["family"]["blend_weight"] == 0.6
    consensus_only = {(i, j) for i, j, kind in intended(60) if kind == "consensus only"}
    assert consensus_only and consensus_only <= pairs_of(record)
    assert set(map(tuple, record["consensus_pairs"])) & consensus_only == consensus_only
    # With weight 0.2, a pair held only by the consensus does not pass the threshold.
    weak = make("light").predict(sequence(60))
    assert weak["family"]["blend_weight"] == 0.2 and not (consensus_only & pairs_of(weak))


def test_family_match_without_usable_pairs_does_not_change_the_pairs(make):
    plain = make().predict(sequence(60))
    rev_note = "the Rfam match lies on the reverse strand: the family is reported, its pairs are not used"
    for kind, note in (("minus strand", rev_note), ("no pairs", None)):
        record = make(kind).predict(sequence(60))
        assert record["tier"] == "F" and record["family"]["blend_weight"] is None
        assert record["consensus_pairs"] == [] and record["pairs"] == plain["pairs"]
        if note is None:
            assert rev_note not in record["warnings"]
        else:
            assert note in record["warnings"]
    assert make("failed").predict(sequence(60))["tier"] == "N"


def test_only_ribosomal_families_contribute_pairs_to_long_sequences(make):
    record = make("ribosomal").predict(sequence(600))
    consensus_only = {(i, j) for i, j, kind in intended(600) if kind == "consensus only"}
    assert record["tier"] == "L" and record["family"]["blend_weight"] == 0.6
    assert consensus_only and consensus_only <= pairs_of(record)
    assert consensus_only <= set(map(tuple, record["consensus_pairs"]))
    assert notation_pairs(record["structure"]) == pairs_of(record)
    other = make("strong").predict(sequence(600))
    assert other["tier"] == "L" and other["family"]["blend_weight"] is None
    assert ("long RNA: the family match is reported, but its pairs are used only for ribosomal RNA families"
            in other["warnings"])


def test_family_search_can_be_skipped_or_unavailable(make, monkeypatch, tmp_path):
    assert make("strong").predict(sequence(60), use_family=False)["tier"] == "N"
    install(monkeypatch, core, "none", tmp_path)
    def fail_cmscan(*args, **kwargs):
        raise AssertionError("cmscan_family must not be called when Rfam is unavailable")
    monkeypatch.setattr(core, "cmscan_family", fail_cmscan)

    for rfam_path in (None, tmp_path / "absent.cm"):
        monkeypatch.setattr(app_config, "CFG", dataclasses.replace(config(tmp_path), rfam_cm=rfam_path))
        model = core.RnaGo()
        assert "Rfam database not configured; family search is off" in model.init_warnings
        rec = model.predict(sequence(60))
        assert rec["tier"] == "N" and "Rfam database not configured; family search is off" in rec["warnings"]
        assert not any("family search failed" in w for w in rec["warnings"])
        # Opting out of family search or lookup suppresses the corresponding missing-resource warning.
        quiet_rec = model.predict(sequence(60), use_family=False, use_lookup=False)
        assert quiet_rec["warnings"] == []


def test_a_failed_rnastructure_run_is_an_error(make, monkeypatch):
    model = make()
    def fail(seq):
        raise RuntimeError("RNAstructure could not score the sequence: data tables not found")
    monkeypatch.setattr(core, "rnastructure_probs", fail)
    with pytest.raises(RuntimeError, match="data tables not found"):
        model.predict(sequence(500))


def test_ambiguous_positions_never_pair(make):
    model = make("strong")
    letters = list(sequence(60))
    letters[0] = "N"
    record = model.predict("".join(letters))
    assert record["sequence"][0] == "A"
    assert any(w.startswith("1 ambiguous positions treated as unpaired") for w in record["warnings"])
    assert not any(1 in p for p in pairs_of(record))
    assert not any(1 in p for p in map(tuple, record["consensus_pairs"]))
    lower = sequence(30).replace("A", "a").replace("C", "c")
    assert model.predict(lower)["pairs"] == model.predict(sequence(30))["pairs"]


def test_input_rules_max_length_and_shutdown(make):
    model = make()
    # "\u00df" * 5 uppercases to "SS" * 5 (length 10), testing non-nucleotide rejection before length check.
    for text, message in (("", "enter an RNA sequence"), ("   \t\n", "enter an RNA sequence"),
                          ("ACGU", "shorter than 10"), ("hello", "nucleotide letters only"),
                          ("\u00df" * 5, "nucleotide letters only"), ("ACGUACGU-1", "nucleotide letters only")):
        with pytest.raises(ValueError, match=message):
            model.predict(text)
    bom_rec = model.predict("\ufeff" + sequence(60))
    bom_rec["models"].append("mutated")
    assert "mutated" not in core.MODELS["v2"]
    with pytest.raises(ValueError, match="the limit is 10000"):
        model.predict("A" * 10001)
    with pytest.raises(ValueError, match="the limit is 25"):
        model.predict("A" * 26, max_length=25)
    for bad_max in (9, 0, True, "50"):
        with pytest.raises(ValueError, match="max_length"):
            model.predict(sequence(20), max_length=bad_max)
    model.close()
    model.close()  # idempotent
    assert model.rnaformer.closed


def test_resources_and_problem_are_checked(monkeypatch, tmp_path):
    monkeypatch.setattr(app_config, "PROBLEM", "bad config")
    with pytest.raises(ValueError, match="bad config"):
        core.RnaGo()
    monkeypatch.setattr(app_config, "PROBLEM", None)
    monkeypatch.setattr(app_config, "CFG", app_config.Config())
    with pytest.raises(RuntimeError, match="RNAGO_RNET_DIR"):
        core.RnaGo().predict(sequence(60))
    missing_dir = dataclasses.replace(config(tmp_path), rnet_dir=tmp_path / "no-such-dir")
    monkeypatch.setattr(app_config, "CFG", missing_dir)
    with pytest.raises(RuntimeError, match="missing local model directory"):
        core.RnaGo().predict(sequence(60))


def test_an_exact_match_returns_the_experimentally_determined_pairs(make):
    # Replace U -> T before lowercasing so DNA letters are actually exercised.
    dna_lower = KNOWN_SEQUENCE.replace("U", "T").lower()
    assert "t" in dna_lower
    record = make(known=True).predict(dna_lower)
    assert record["tier"] == "K" and record["pairs"] == KNOWN_PAIRS
    assert "display_pairs" not in record
    assert "confidence" not in record and "confidence_kind" not in record and "method" not in record
    assert record["models"] == [] and record["family"] is None and record["windows"] is None
    assert record["known_structure"] == {"entry": "1abc_A", "method": "x-ray diffraction", "resolution": "1.5",
                                         "released": "2020-01-01"}
    assert record["consensus_pairs"] == []
    assert notation_pairs(record["structure"]) == set(KNOWN_PAIRS)


def test_only_an_exact_sequence_is_looked_up(make):
    model = make(known=True)
    assert model.predict("A" + KNOWN_SEQUENCE)["tier"] == "N"
    record = model.predict("N" + KNOWN_SEQUENCE[1:])
    assert record["tier"] == "N" and any(w.endswith("an exact match is not looked up") for w in record["warnings"])


def test_a_known_structure_is_returned_at_any_length(make, tmp_path):
    model = make(known=True)
    sequence_ = "A" * (core.MAX_LENGTH + 1)
    table = known_table(tmp_path, pairs="10-20;11-19", sequence=sequence_)
    model.known = core.load_known(table)
    record = model.predict(sequence_)
    assert record["tier"] == "K" and record["pairs"] == [(10, 20), (11, 19)]
    with pytest.raises(ValueError, match="the limit is 10000"):
        model.predict("A" * (core.MAX_LENGTH + 2) + "C")   # 10,003 nt without an entry


def test_load_known_validation_and_missing_table(make, tmp_path):
    model = make()
    assert "table of known structures not found; exact matches are not recognized" in model.init_warnings
    assert model.predict(KNOWN_SEQUENCE)["tier"] == "N"
    broken = tmp_path / "broken.csv.gz"
    for body, msg in (
        ("entry,sequence,pairs,method,resolution,release_date\n1abc_A,ACGUACGUACGUACGUACGU,5-30,,,\n", "outside its sequence"),
        ("entry,sequence,pairs,method,resolution,release_date\n1abc_A,ACGUACGUACGUACGUACGU,bad,,,\n", "malformed pair"),
        ("entry,sequence,pairs,method,resolution,release_date\n1a,ACGUACGUAC,1-10,,,\n2a,ACGUACGUAC,2-9,,,\n", "duplicate"),
        ("bad,header\nx,y\n", "cannot be read"),
    ):
        with gzip.open(broken, "wt", encoding="utf-8") as out:
            out.write(body)
        with pytest.raises(ValueError, match=msg):
            core.load_known(broken)
    unpaired = known_table(tmp_path, pairs="", sequence="A" * 12)
    assert core.load_known(unpaired)["A" * 12]["pairs"] == set()


def test_two_partners_of_one_position_in_a_known_structure_are_shown_consistently(make, tmp_path):
    model = make(known=True)
    model.known = {KNOWN_SEQUENCE: core.load_known(known_table(tmp_path, pairs="2-9;2-11;13-20"))[KNOWN_SEQUENCE]}
    record = model.predict(KNOWN_SEQUENCE)
    assert record["pairs"] == [(2, 9), (2, 11), (13, 20)] and record["pseudoknot_pairs"] == []
    assert record["display_pairs"] == [(2, 9), (13, 20)]
    assert notation_pairs(record["structure"]) == {(2, 9), (13, 20)}
    assert any("Structure and dot-bracket omit 1 of 3 pairs" in w and "Arcs" in w for w in record["warnings"])


def test_the_notation_of_short_entries_of_the_shipped_table_shows_their_pairs(make):
    """A check on the real table: its notation shows pairs of the entry and nothing else."""
    model = make()
    checked = sharing = 0
    for text, known in core.load_known(DEFAULTS["lookup"]).items():
        if len(known["pairs"]) > 60:
            continue
        record = model.known_record(text, known, [])
        shown = notation_pairs(record["structure"])
        assert shown <= known["pairs"] and record["pairs"] == sorted(known["pairs"]), known["entry"]
        positions = [p for pair in shown for p in pair]
        assert len(positions) == len(set(positions))
        checked += 1
        sharing += any("share a nucleotide" in w for w in record["warnings"])
    assert checked > 300 and sharing > 100


def test_long_ribosomal_reverse_strand_and_empty_consensus_warnings(make, monkeypatch):
    def reverse_rrna(seq, tmpdir, align):
        return {"family": "LSU_rRNA_bacteria", "accession": "RF02541", "evalue": 1e-30,
                "strand": "-", "qcov": 0.95, "pairs": set(), "coverage": 0.0}, None
    model = make()
    monkeypatch.setattr(core, "cmscan_family", reverse_rrna)
    rec = model.predict(sequence(600))
    assert rec["tier"] == "L" and rec["family"]["blend_weight"] is None
    assert "the Rfam match lies on the reverse strand: the family is reported, its pairs are not used" in rec["warnings"]
    assert not any("only for ribosomal RNA families" in w for w in rec["warnings"])

    def failed_rrna(seq, tmpdir, align):
        return ({"family": "SSU_rRNA_eukarya", "accession": "RF01960", "evalue": 1e-30,
                 "strand": "+", "qcov": 0.95, "pairs": set(), "coverage": 0.0},
                "the family match could not be aligned; the family is reported, its pairs are not used")
    monkeypatch.setattr(core, "cmscan_family", failed_rrna)
    rec = model.predict(sequence(600))
    assert rec["tier"] == "L" and rec["family"]["blend_weight"] is None
    assert "the family match could not be aligned; the family is reported, its pairs are not used" in rec["warnings"]
    assert not any("only for ribosomal RNA families" in w for w in rec["warnings"])


def test_parse_sto_handles_interleaved_blocks_filters_and_errors(tmp_path):
    sto = tmp_path / "q.sto"
    # Includes an unrelated #=GC SS_cons_extra line that must be ignored, plus . and ~ gaps and G-U wobble.
    sto.write_text(
        "# STOCKHOLM 1.0\n"
        "q            GGG.AA\n"
        "#=GC SS_cons <<<...\n"
        "#=GC SS_cons_extra >>>...\n"
        "q            A~CCUU\n"
        "#=GC SS_cons ..>>>.\n"
        "//\n",
        encoding="utf-8",
    )
    pairs, cov, ok = core.parse_sto(sto, "q", "GGGAAACCUU")
    assert ok and pairs == {(1, 9), (2, 8), (3, 7)} and cov == pytest.approx(10 / 12)
    # Non-canonical (2-7: C-A) and too-close (3-6: G-C, span 3) pairs are ignored.
    sto.write_text("# STOCKHOLM 1.0\nq            ACGACAUU\n#=GC SS_cons <([..])>\n//\n", encoding="utf-8")
    pairs, cov, ok = core.parse_sto(sto, "q", "ACGACAUU")
    assert ok and pairs == {(1, 8)}
    assert core.parse_sto(sto, "q", "ACGU") == (set(), 0.0, False)


def test_cmscan_family_handles_hits_minus_strand_and_failures(monkeypatch, tmp_path):
    monkeypatch.setattr(app_config, "CFG", dataclasses.replace(config(tmp_path), rfam_cm=tmp_path / "Rfam.cm"))
    seq = "GGGAAACCCU"
    called = []

    def run_ok(cmd, **kw):
        called.append(cmd[0])
        if cmd[0] == "cmscan":
            tbl = Path(cmd[cmd.index("--tblout") + 1])
            tbl.write_text(
                "# header\n"
                "FamB RF00002 q - cm 1 10 1 10 + no 1 0.5 0.0 20.0 1e-10 !\n"
                "FamA RF00001 q - cm 1 10 1 10 + no 1 0.5 0.0 30.0 1e-25 !\n",
                encoding="utf-8",
            )
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")
        if cmd[0] == "cmfetch":
            kw["stdout"].write("CM")
            return types.SimpleNamespace(returncode=0, stderr="")
        if cmd[0] == "cmalign":
            Path(cmd[cmd.index("-o") + 1]).write_text("# STOCKHOLM 1.0\nq GGGAAACCCU\n#=GC SS_cons (((....)))\n//\n",
                                                      encoding="utf-8")
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")
        raise AssertionError(cmd)

    monkeypatch.setattr(subprocess, "run", run_ok)
    hit, warn = core.cmscan_family(seq, tmp_path, align=True)
    assert warn is None and hit["family"] == "FamA" and hit["pairs"] == {(1, 10), (2, 9), (3, 8)}

    # Minus-strand hit returns family metadata without invoking cmfetch/cmalign.
    called.clear()
    def run_minus(cmd, **kw):
        called.append(cmd[0])
        assert cmd[0] == "cmscan"
        tbl = Path(cmd[cmd.index("--tblout") + 1])
        tbl.write_text("# header\nFamA RF00001 q - cm 1 10 10 1 - no 1 0.5 0.0 30.0 1e-25 !\n", encoding="utf-8")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", run_minus)
    hit, warn = core.cmscan_family(seq, tmp_path, align=True)
    assert warn is None and hit["strand"] == "-" and hit["pairs"] == set() and called == ["cmscan"]

    def run_timeout(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 1)
    monkeypatch.setattr(subprocess, "run", run_timeout)
    hit, warn = core.cmscan_family(seq, tmp_path, align=True)
    assert hit is None and "TimeoutExpired" in warn


def test_long_probs_averages_overlapping_windows_exactly(make, monkeypatch):
    model = make()
    seen = []
    def fake_probs(seq, mask, warnings):
        idx = len(seen) + 1
        seen.append(len(seq))
        return np.full((len(seq), len(seq)), float(idx), dtype=np.float32)
    monkeypatch.setattr(model, "probs", fake_probs)
    P = model.long_probs("A" * 800, [False] * 800, [])
    assert seen == [512, 512, 288]
    assert P[0, 10] == pytest.approx(1.0)
    assert P[256, 500] == pytest.approx(1.5)
    assert P[512, 700] == pytest.approx(2.5)
    assert P[768, 799] == pytest.approx(3.0)
    assert P[0, 600] == pytest.approx(0.0)


def test_lazy_loading_and_context_manager(monkeypatch, tmp_path):
    table = known_table(tmp_path)
    empty_models = app_config.Config(lookup=table)
    monkeypatch.setattr(app_config, "PROBLEM", None)
    monkeypatch.setattr(app_config, "CFG", empty_models)
    with core.RnaGo() as model:
        assert model.predict(KNOWN_SEQUENCE)["tier"] == "K"
        assert model.rnet is None and model.rnaformer is None
    assert model.closed
    with pytest.raises(RuntimeError, match="closed"):
        model.predict(KNOWN_SEQUENCE)


def test_edge_case_guards_nan_bracket_exhaustion_and_lookup_header(make, monkeypatch, tmp_path):
    from rnago.structure import clean_sequence
    with pytest.raises(ValueError, match="nucleotide letters"):
        clean_sequence(float("nan"))

    # >30 mutually crossing pairs fall back cleanly with display_pairs and warning (no double-counting).
    model = make()
    many_cross = [(i, i + 32) for i in range(1, 33)]
    rec = model._record("A" * 64, many_cross, tier="N")
    assert len(rec["pairs"]) == 32 and len(rec["display_pairs"]) == 30
    assert notation_pairs(rec["structure"]) == set(rec["display_pairs"])
    assert any("omit 2 of 32 pairs that exceed" in w for w in rec["warnings"])
    rec_k = model.known_record("A" * 64, {
        "pairs": set(many_cross) | {(1, 34)}, "entry": "x", "method": "x-ray", "resolution": "1.5", "released": "2020-01-01",
    }, [])
    assert any("omit 1 of 33 pairs that share" in w for w in rec_k["warnings"])
    assert any("omit 2 of 33 pairs that exceed" in w for w in rec_k["warnings"])

    # Direct probs() on an open, unloaded RnaGo lazily loads the model instead of claiming it is closed.
    assert model.rnet is None and model.probs(sequence(20), [False] * 20, []).shape == (20, 20)

    # Non-finite expert scores raise ValueError rather than poisoning downstream math.
    bad_mat = np.zeros((20, 20), dtype=np.float32)
    bad_mat[0, 10] = np.nan
    monkeypatch.setattr(core, "rnet_probs", lambda *a: bad_mat)
    with pytest.raises(ValueError, match="non-finite"):
        model.probs(sequence(20), [False] * 20, [])

    # 0-row wrong-header lookup CSV is rejected; UTF-8 BOM lookup CSV is accepted.
    bad_lookup = tmp_path / "bad_hdr.csv.gz"
    with gzip.open(bad_lookup, "wt", encoding="utf-8") as fh:
        fh.write("wrong,columns\n")
    with pytest.raises(ValueError, match="missing required columns"):
        core.load_known(bad_lookup)
    bom_lookup = tmp_path / "bom.csv.gz"
    with gzip.open(bom_lookup, "wt", encoding="utf-8-sig") as fh:
        fh.write("entry,sequence,pairs,method,resolution,release_date\n1abc_A,GGGAAACCCC,1-10,x-ray,1.5,2020-01-01\n")
    assert "GGGAAACCCC" in core.load_known(bom_lookup)


def test_lookup_toggle_and_worker_restart(make, monkeypatch):
    model = make(known=True)
    assert model.predict(KNOWN_SEQUENCE, use_lookup=False)["tier"] == "N"

    calls = []
    class FlakyBridge:
        def __init__(self):
            self.closed = False
            calls.append("init")
        def probs(self, seq):
            if len(calls) == 1:
                raise RuntimeError("worker crashed")
            return matrix(seq, "RNAformer")
        def close(self):
            self.closed = True
            calls.append("close")
    model = make()
    monkeypatch.setattr(core, "RnaformerBridge", FlakyBridge)
    with pytest.raises(RuntimeError, match="worker crashed"):
        model.predict(sequence(60))
    assert calls == ["init", "close"] and model.rnaformer is None
    assert model.predict(sequence(60))["tier"] == "N"
    assert calls == ["init", "close", "init"]
