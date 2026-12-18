"""Base models that score candidate base pairs.

Each returns a matrix of scores for the upper triangle; the two neural models return a
symmetric matrix. RNAformer runs in a persistent worker process so it can use its own
Python environment if configured.
"""
import json
import math
import subprocess
import sys
import tempfile
import threading
from contextlib import suppress
from pathlib import Path

import numpy as np

from . import config


def _run_rnastructure(cmd, env, exe, out_path, verb):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env, timeout=300)
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"RNAstructure timed out while trying to {verb}: {e}") from e
    except OSError as e:
        raise RuntimeError(f"RNAstructure executable could not start from {exe}: {e}") from e
    if (r.returncode != 0 or not out_path.is_file() or out_path.stat().st_size == 0
            or "complete with errors" in r.stderr.lower()):
        detail = (r.stderr.strip() or r.stdout.strip())[-300:] or f"exit status {r.returncode}"
        raise RuntimeError(f"RNAstructure could not {verb}: {detail}")


def rnastructure_probs(seq):
    """Pair scores from RNAstructure's partition function."""
    cfg = config.CFG
    if not cfg.rnastructure_exe or not cfg.datapath:
        raise RuntimeError("RNAstructure is not configured; run `rnago setup`")
    exe = Path(cfg.rnastructure_exe)
    with tempfile.TemporaryDirectory(prefix="rnago_rs_") as td:
        fa, pfs, txt = Path(td) / "in.fa", Path(td) / "out.pfs", Path(td) / "out.txt"
        fa.write_text(f">x\n{seq.upper()}\n", encoding="utf-8")
        env = dict(cfg.program_env(), DATAPATH=str(cfg.datapath))
        _run_rnastructure([str(exe / "partition"), str(fa), str(pfs)], env, exe, pfs, "score the sequence")
        _run_rnastructure([str(exe / "ProbabilityPlot"), str(pfs), str(txt), "-t", "-min", "0.001"],
                          env, exe, txt, "read the pair probabilities")
        L = len(seq)
        P = np.zeros((L, L), dtype=np.float32)
        with txt.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                f = line.split()
                if len(f) != 3:
                    continue
                try:
                    i, j, neg_log10 = int(f[0]), int(f[1]), float(f[2])
                except ValueError:
                    continue
                if 1 <= i <= L and 1 <= j <= L and math.isfinite(neg_log10):
                    try:
                        p = 10 ** (-neg_log10)
                    except OverflowError:
                        continue
                    if math.isfinite(p) and p >= 1e-3:
                        P[i - 1, j - 1] = min(p, 1.0)
        return P


def rnet_probs(model, tok, seq, device):
    """Pair scores from RibonanzaNet-SS."""
    import torch
    enc = {k: v.to(device) for k, v in tok(seq, return_tensors="pt").items()}
    with torch.no_grad():
        logits = model(**enc).logits_ss
    if logits.dim() == 4:
        logits = logits[..., 0]
    p = torch.sigmoid(logits[0]).float().cpu().numpy()
    if not np.isfinite(p).all():
        raise RuntimeError("RibonanzaNet-SS produced non-finite pair scores")
    L = min(len(seq), p.shape[0], p.shape[1])
    return (p[:L, :L] + p[:L, :L].T) / 2


def _kill_proc(proc):
    if proc is not None:
        with suppress(OSError):
            proc.kill()


class RnaformerBridge:
    """Sends sequences to the RNAformer worker process and receives pair scores."""

    worker = Path(__file__).with_name("_rnaformer_worker.py")
    timeout = 3600                                      # seconds to wait for one answer

    def __init__(self):
        self.lock = threading.Lock()
        self._state_lock = threading.Lock()
        self.p = None
        cfg = config.CFG
        if not cfg.rnaformer_python or not cfg.rnaformer_dir:
            raise RuntimeError("RNAformer is not configured; run `rnago setup`")
        try:
            proc = subprocess.Popen([str(cfg.rnaformer_python), str(self.worker), str(cfg.rnaformer_dir)],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                    encoding="utf-8", errors="replace", bufsize=1)
            with self._state_lock:
                self.p = proc
            ready = self._answer(proc)
            if not ready.get("ready"):
                raise RuntimeError(f"it reported {ready}")
        except BaseException as e:
            self._terminate()
            if isinstance(e, (OSError, RuntimeError)):
                raise RuntimeError(f"the RNAformer process could not start ({e}); python={cfg.rnaformer_python}, "
                                   f"checkpoint prefix={cfg.rnaformer_dir}") from e
            raise

    def _terminate(self):
        with self._state_lock:
            proc, self.p = self.p, None
        if proc is None:
            return
        _kill_proc(proc)
        with suppress(OSError):
            proc.wait()
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                with suppress(OSError):
                    stream.close()

    def _answer(self, proc):
        """Read the next JSON object from `proc`; forward other lines to stderr."""
        done = threading.Event()
        alarm = threading.Timer(self.timeout, lambda: None if done.is_set() else _kill_proc(proc))
        alarm.daemon = True
        alarm.start()
        try:
            while True:
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"its process stopped before it answered, which happens when it runs out of "
                                       f"memory, or it gave no answer within {self.timeout} seconds")
                with suppress(ValueError):
                    msg = json.loads(line)
                    if isinstance(msg, dict):
                        return msg
                if sys.stderr is not None:
                    with suppress(OSError):
                        sys.stderr.write(line)
        finally:
            done.set()
            alarm.cancel()
            alarm.join()

    def probs(self, seq):
        with self.lock:
            with self._state_lock:
                proc = self.p
            if proc is None:
                raise RuntimeError("RNAformer: the worker process is not running")
            try:
                proc.stdin.write(json.dumps({"seq": seq}) + "\n")
                proc.stdin.flush()
                r = self._answer(proc)
            except (OSError, RuntimeError, ValueError) as e:
                self._terminate()
                raise RuntimeError(f"RNAformer: {e}") from e
            except BaseException:
                self._terminate()
                raise
        if "error" in r:
            raise RuntimeError(f"RNAformer: {str(r['error'])[:200]}")
        if not {"i", "j", "p"} <= r.keys():
            raise RuntimeError(f"RNAformer: an unexpected answer ({str(r)[:200]})")
        L = len(seq)
        P = np.zeros((L, L), np.float32)
        try:
            ia = np.asarray(r["i"], dtype=int)
            ja = np.asarray(r["j"], dtype=int)
            pa = np.asarray(r["p"], dtype=np.float32)
            if ia.ndim != 1 or ja.ndim != 1 or pa.ndim != 1 or not (len(ia) == len(ja) == len(pa)):
                raise ValueError("mismatched score array shapes")
            if len(ia) and (int(ia.min()) < 0 or int(ja.max()) >= L or not bool((ia < ja).all())):
                raise ValueError("pair indices out of upper-triangle range")
            if len(pa) and not bool(np.isfinite(pa).all()):
                raise ValueError("non-finite pair scores")
            P[ia, ja] = pa
        except (ValueError, IndexError, TypeError, OverflowError) as e:
            raise RuntimeError(f"RNAformer: malformed pair scores ({e})") from e
        return P + P.T

    def close(self):
        """Stop the worker process safely, even if a request is in flight."""
        with self._state_lock:
            proc, self.p = self.p, None
        if proc is None:
            return
        acquired = self.lock.acquire(blocking=False)
        if not acquired:
            _kill_proc(proc)
            self.lock.acquire()
        try:
            if proc.stdin is not None:
                with suppress(OSError):
                    proc.stdin.close()
            if acquired:
                try:
                    with suppress(OSError):
                        proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    _kill_proc(proc)
                    with suppress(OSError):
                        proc.wait()
            else:
                with suppress(OSError):
                    proc.wait()
        finally:
            if proc.stdout is not None:
                with suppress(OSError):
                    proc.stdout.close()
            self.lock.release()
