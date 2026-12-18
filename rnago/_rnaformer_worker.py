"""Persistent RNAformer process, started by rnago.experts.RnaformerBridge.

    python _rnaformer_worker.py <prefix>

One JSON request per line on standard input, one JSON response per line on standard output:
  request : {"seq": "ACGU..."}
  response: {"i": [...], "j": [...], "p": [...]}   0-based pairs of the upper triangle, p >= 1e-3
            or {"error": "..."}
`<prefix>_state_dict_bprna.pth` and `<prefix>_config_bprna.yml` hold the checkpoint and its
configuration. The RNAformer source tree lies two directories above the prefix.
"""
import importlib.util
import json
import os
import sys
from pathlib import Path


def _quiet_from_package():
    """Run rnago.quiet() without adding the parent env's site-packages to sys.path."""
    pkg_dir = Path(__file__).resolve().parent

    def _is_pkg_dir(entry):
        try:
            return Path(entry).resolve() == pkg_dir
        except (OSError, RuntimeError):
            return False

    sys.path = [p for p in sys.path if not _is_pkg_dir(p)]
    spec = importlib.util.spec_from_file_location("_rnago_init", pkg_dir / "__init__.py")
    if spec is not None and spec.loader is not None:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.quiet()


def attention_rows(forward):
    """The first spatial axis batches independent rows; never split the softmax axis."""
    import torch

    def run(pair_act, attention_mask=None):
        if pair_act.size(1) <= 128:
            return forward(pair_act, attention_mask)
        result = torch.empty_like(pair_act)
        for start in range(0, pair_act.size(1), 16):
            rows = slice(start, start + 16)
            mask = None if attention_mask is None else attention_mask[:, rows]
            result[:, rows] = forward(pair_act[:, rows], mask)
        return result
    return run


def convolution_rows(layer):
    """Normalize globally, then keep both 3x3 convolution neighborhoods at tile boundaries."""
    import torch

    forward = layer.forward
    halo = layer.conv1.padding[0] + layer.conv2.padding[0]

    def run(x):
        if x.size(1) <= 128:
            return forward(x)
        normalized = layer.input_norm(x.permute(0, 3, 1, 2))
        result = torch.empty_like(normalized)
        for start in range(0, x.size(1), 32):
            end = min(x.size(1), start + 32)
            first = max(0, start - halo)
            tile = normalized[:, :, first:end + halo]
            out = layer.conv2(layer.act(layer.conv1(tile)))
            result[:, :, start:end] = out[:, :, start - first:end - first]
        return result.permute(0, 2, 3, 1)
    return run


def main(prefix):
    # Isolate JSON-line RPC on fd >= 3 before any third-party imports, even if fd 2 is closed.
    try:
        import fcntl
        proto_fd = fcntl.fcntl(1, fcntl.F_DUPFD_CLOEXEC, 3)
    except (ImportError, AttributeError, OSError):
        proto_fd = os.dup(1)
    try:
        os.dup2(2, 1)
    except OSError:
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, 1)
        finally:
            os.close(devnull)
    proto = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)

    def send(payload):
        proto.write(json.dumps(payload) + "\n")
        proto.flush()

    try:
        _quiet_from_package()
        import numpy as np
        import torch

        resolved = Path(prefix).resolve()
        if len(resolved.parents) < 2:
            raise ValueError(f"RNAformer prefix must lie inside the RNAformer source tree: {prefix}")
        sys.path.insert(0, str(resolved.parents[1]))
        from RNAformer.model.RNAformer import RiboFormer
        from RNAformer.module.axial_attention import Attention2d
        from RNAformer.module.feed_forward import ConvFeedForward
        from RNAformer.utils.configuration import Config

        cfg = Config(config_file=f"{prefix}_config_bprna.yml")
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        use_bf16 = (
            dev == "cuda"
            and torch.cuda.is_bf16_supported()
            and (torch.version.hip is not None or torch.cuda.get_device_capability()[0] >= 8)
        )
        if not (use_bf16 and torch.version.cuda is not None):
            cfg.RNAformer.flash_attn = False
        model = RiboFormer(cfg.RNAformer)
        # The checkpoint was saved on a GPU: map it to the CPU first, so that it also loads without one.
        state = torch.load(f"{prefix}_state_dict_bprna.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model = model.to(dev).bfloat16().eval() if use_bf16 else model.to(dev).eval()
        if dev == "cpu":
            for module in model.modules():
                if isinstance(module, Attention2d):
                    module.forward = attention_rows(module.forward)
                elif isinstance(module, ConvFeedForward):
                    module.forward = convolution_rows(module)
        dt = torch.bfloat16 if use_bf16 else torch.float32
        stoi = dict(zip(["A", "C", "G", "U", "N"], range(5), strict=True))
    except Exception as e:
        try:
            send({"ready": False, "error": repr(e)})
        except BrokenPipeError:
            pass
        return

    try:
        send({"ready": True})
    except BrokenPipeError:
        return

    for line in sys.stdin:
        try:
            q = json.loads(line)["seq"]
            with torch.no_grad():
                s = torch.tensor([[stoi[c] for c in q]], dtype=torch.long, device=dev)
                L = torch.tensor([len(q)], dtype=torch.long, device=dev)
                pdb = torch.tensor([[1.0]], dtype=dt, device=dev)
                logits, _ = model(s, L, pdb)
            p = torch.sigmoid(logits[0, :, :, -1].float()).cpu().numpy()
            if not np.isfinite(p).all():
                raise ValueError("RNAformer produced non-finite pair scores")
            P = (p + p.T) / 2
            i, j = np.nonzero(np.triu(P >= 1e-3, 1))
            send({"i": i.tolist(), "j": j.tolist(), "p": P[i, j].tolist()})
        except BrokenPipeError:
            return
        except Exception as e:  # reported to the predictor that sent the sequence
            try:
                send({"error": repr(e)})
            except BrokenPipeError:
                return


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python _rnaformer_worker.py <prefix>")
    main(sys.argv[1])
