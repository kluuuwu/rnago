"""Tests of the base model wrappers and RNAformer CPU tiling helpers."""
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from rnago import config, experts


def test_rnastructure_probs_parses_output_and_reports_errors(monkeypatch, tmp_path):
    exe = tmp_path / "bin"
    exe.mkdir()
    monkeypatch.setattr(config, "CFG", types.SimpleNamespace(
        rnastructure_exe=exe, datapath="/tables", program_env=lambda: {"PATH": "/usr/bin"}))

    seen_env = []
    def run_ok(cmd, **kw):
        seen_env.append(kw["env"])
        if cmd[0].endswith("partition"):
            Path(cmd[2]).write_text("pfs", encoding="utf-8")
        else:
            # Header, valid entries, below-threshold entry, out-of-bounds entry, non-numeric line.
            Path(cmd[2]).write_text(
                "10\ni j -log10(P)\n1 10 0.30103\n2 9 4.0\n0 5 0.1\n1 99 0.1\n3 8 -999\n4 7 -inf\nbad line here\n",
                encoding="utf-8",
            )
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", run_ok)
    P = experts.rnastructure_probs("GGGAAACCCC")
    assert seen_env[0]["DATAPATH"] == "/tables"
    assert P[0, 9] == pytest.approx(10 ** -0.30103, rel=1e-4)
    assert P[1, 8] == 0.0  # 1e-4 < 1e-3 threshold
    assert np.count_nonzero(P) == 1

    # Exit-0 RNAstructure failure with "complete with errors" on stderr must raise RuntimeError.
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: (
        Path(cmd[2]).write_text("x", encoding="utf-8"),
        types.SimpleNamespace(returncode=0, stdout="", stderr="Single strand partition function complete with errors.\n"),
    )[1])
    with pytest.raises(RuntimeError, match="complete with errors"):
        experts.rnastructure_probs("GGGAAACCCC")

    def run_timeout(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 300)
    monkeypatch.setattr(subprocess, "run", run_timeout)
    with pytest.raises(RuntimeError, match="timed out"):
        experts.rnastructure_probs("GGGAAACCCC")

    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: types.SimpleNamespace(returncode=2, stdout="stdout err", stderr=""))
    with pytest.raises(RuntimeError, match="stdout err"):
        experts.rnastructure_probs("GGGAAACCCC")


def test_rnet_probs_symmetrizes_3d_and_4d_logits():
    import torch

    class FakeModel:
        def __init__(self, four_d):
            self.four_d = four_d
        def __call__(self, **enc):
            logits = torch.tensor([[[0.0, 2.0, 0.0, 0.0],
                                    [0.0, 0.0, 0.0, 0.0],
                                    [0.0, 0.0, 0.0, 0.0],
                                    [0.0, 0.0, 0.0, 0.0]]], dtype=torch.float32)
            if self.four_d:
                logits = logits.unsqueeze(-1)
            return types.SimpleNamespace(logits_ss=logits)

    def fake_tok(seq, return_tensors):
        return {"input_ids": torch.zeros((1, len(seq)), dtype=torch.long)}

    for four_d in (False, True):
        P = experts.rnet_probs(FakeModel(four_d), fake_tok, "ACGU", "cpu")
        expected = float((torch.sigmoid(torch.tensor(2.0)) + 0.5) / 2)
        assert P.shape == (4, 4) and P[0, 1] == P[1, 0] == pytest.approx(expected)


def test_rnaformer_bridge_ignores_stray_output_and_handles_errors(tmp_path, monkeypatch, capsys):
    script = tmp_path / "worker.py"
    script.write_text(
        "import json, sys\n"
        "print('a message from a library', flush=True)\n"
        "print('42', flush=True)\n"  # non-dict JSON scalar must be forwarded to stderr, not break protocol
        "print(json.dumps({'ready': True}), flush=True)\n"
        "for line in sys.stdin:\n"
        "    q = json.loads(line)['seq']\n"
        "    if q.startswith('U'):\n"
        "        print(json.dumps({'error': 'boom'}), flush=True)\n"
        "    elif q.startswith('G'):\n"
        "        print(json.dumps({'i': [-1], 'j': [5], 'p': [0.5]}), flush=True)\n"
        "    elif q.startswith('C'):\n"
        "        print('{\"i\": [0], \"j\": [5], \"p\": [NaN]}', flush=True)\n"
        "    elif q.startswith('A') and len(q) > 10:\n"
        "        import time; time.sleep(10)\n"
        "    else:\n"
        "        print('more output', flush=True)\n"
        "        print(json.dumps({'i': [0, 1], 'j': [5, 4], 'p': [0.5, 0.25]}), flush=True)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "CFG", types.SimpleNamespace(rnaformer_python=sys.executable, rnaformer_dir="x"))
    monkeypatch.setattr(experts.RnaformerBridge, "worker", script)
    bridge = experts.RnaformerBridge()
    try:
        scores = bridge.probs("ACGUACGU")
        assert scores[0, 5] == scores[5, 0] == np.float32(0.5) and scores[1, 4] == np.float32(0.25)
        err = capsys.readouterr().err
        assert "a message from a library" in err and "42" in err
        with pytest.raises(RuntimeError, match="RNAformer: boom"):
            bridge.probs("UCGUACGU")
        with pytest.raises(RuntimeError, match="malformed pair scores"):
            bridge.probs("GCGUACGU")
        with pytest.raises(RuntimeError, match="non-finite"):
            bridge.probs("CCGUACGU")
        # Closing while probs() is blocked in another thread reaps proc and closes pipes cleanly.
        import threading
        proc_ref = bridge.p
        err_holder = []
        t = threading.Thread(target=lambda: err_holder.append(
            pytest.raises(RuntimeError, bridge.probs, "A" * 12)
        ))
        t.start()
        import time
        time.sleep(0.15)
        bridge.close()
        t.join(timeout=5)
        assert not t.is_alive() and len(err_holder) == 1
        assert proc_ref.returncode is not None and proc_ref.stdout.closed
    finally:
        bridge.close()
        bridge.close()  # idempotent
    with pytest.raises(RuntimeError, match="not running"):
        bridge.probs("ACGUACGU")

    for answer, message in (
        ("print('loading the model')\n", "could not start"),
        ("import json; print(json.dumps({'ready': False, 'why': 'no checkpoint'}))\n", "it reported"),
    ):
        script.write_text(answer, encoding="utf-8")
        with pytest.raises(RuntimeError, match=message):
            experts.RnaformerBridge()

    monkeypatch.setattr(config, "CFG", types.SimpleNamespace(
        rnaformer_python=str(tmp_path / "missing-python"), rnaformer_dir="x"))
    with pytest.raises(RuntimeError, match="could not start"):
        experts.RnaformerBridge()


def test_rnaformer_cpu_tiling_matches_untiled():
    import torch
    from rnago._rnaformer_worker import attention_rows, convolution_rows

    torch.manual_seed(0)

    class TinyAttn(torch.nn.Module):
        def __init__(self, d=4):
            super().__init__()
            self.proj = torch.nn.Linear(d, d)
        def forward(self, pair_act, attention_mask=None):
            q = self.proj(pair_act)
            scores = torch.matmul(q, q.transpose(-1, -2))
            if attention_mask is not None:
                scores = scores + attention_mask.unsqueeze(-1)
            return torch.matmul(torch.softmax(scores, dim=-1), q)

    attn = TinyAttn().eval()
    for n in (32, 140):  # untiled fast path (<=128) and tiled path (>128)
        x = torch.randn(1, n, n, 4)
        mask = torch.randn(1, n, n)
        with torch.no_grad():
            assert torch.allclose(attn(x, mask), attention_rows(attn.forward)(x, mask), atol=1e-6)
            assert torch.allclose(attn(x, None), attention_rows(attn.forward)(x, None), atol=1e-6)

    class TinyConvFF(torch.nn.Module):
        def __init__(self, c=4):
            super().__init__()
            self.input_norm = torch.nn.InstanceNorm2d(c, affine=True)
            self.conv1 = torch.nn.Conv2d(c, c, kernel_size=3, padding=1)
            self.act = torch.nn.ReLU()
            self.conv2 = torch.nn.Conv2d(c, c, kernel_size=3, padding=1)
        def forward(self, t):
            t = self.input_norm(t.permute(0, 3, 1, 2))
            return self.conv2(self.act(self.conv1(t))).permute(0, 2, 3, 1)

    conv = TinyConvFF().eval()
    for n in (32, 140):
        x = torch.randn(1, n, n, 4)
        with torch.no_grad():
            assert torch.allclose(conv(x), convolution_rows(conv)(x), atol=1e-5)
