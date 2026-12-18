"""Desktop window and self-contained HTML viewer for predicted structures.

    rnago app [--max-length N]

The window displays `rnago/viewer/index.html` using the operating system's browser engine.
Nothing travels over a network: the page calls this process for each prediction.
"""
import ctypes
import importlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from .structure import clean_sequence, validate_max_length

PAGE = Path(__file__).with_name("viewer") / "index.html"
DEFAULT_MAX_LENGTH = 3000
_TEMPLATE_CACHE = (None, None, None, None)
_QT_LOCK = threading.Lock()
_QT_CLIP = None  # (qt_app, receiver, event_type, pending_queue, closed_flag)


def _template():
    global _TEMPLATE_CACHE
    path = Path(PAGE)
    st = path.stat()
    cache = _TEMPLATE_CACHE
    if cache[:3] == (path, st.st_mtime_ns, st.st_size):
        return cache[3]
    text = path.read_text(encoding="utf-8")
    _TEMPLATE_CACHE = (path, st.st_mtime_ns, st.st_size, text)
    return text


def render(record):
    """Return the viewer page with `record` embedded as a self-contained HTML string."""
    # Escaping "<" and ">" prevents "</script>", "<!--", "-->" and "<script" in the JSON script block.
    data = json.dumps(record, allow_nan=False).replace("<", "\\u003c").replace(">", "\\u003e")
    page = _template()
    if page.count("<!--PREDICTION-->") != 1:
        raise RuntimeError("viewer page has no single prediction slot")
    return page.replace("<!--PREDICTION-->",
                        f'<script type="application/json" id="prediction">{data}</script>')


def _qt_event_id(ev_type):
    return getattr(ev_type, "value", ev_type)


def _qt_event_type(QtCore):
    if hasattr(QtCore.QEvent, "registerEventType"):
        ev_id = QtCore.QEvent.registerEventType()
        return ev_id if ev_id >= 0 else None
    if hasattr(QtCore.QEvent, "User"):
        return QtCore.QEvent.User
    ev_enum = getattr(QtCore.QEvent, "Type", None)
    return getattr(ev_enum, "User", None)


def _make_qt_event(QtCore, ev_id):
    ev_enum = getattr(QtCore.QEvent, "Type", None)
    if callable(ev_enum):
        try:
            return QtCore.QEvent(ev_enum(ev_id))
        except (TypeError, ValueError):
            pass
    return QtCore.QEvent(ev_id)


def _drain_pending(pending):
    try:
        while True:
            _, done, _, _, _ = pending.get_nowait()
            done.set()
    except queue.Empty:
        pass


def _qt_copy(text):
    """Copy text via Qt's native clipboard on the GUI thread when pywebview[qt] is active."""
    global _QT_CLIP
    QtCore = qt_app = None
    for mod in ("qtpy", "PyQt6", "PySide6", "PyQt5", "PySide2"):
        if mod not in sys.modules:
            continue
        try:
            c = importlib.import_module(f"{mod}.QtCore")
            w = importlib.import_module(f"{mod}.QtWidgets")
            inst = w.QApplication.instance()
            if inst is not None:
                QtCore, qt_app = c, inst
                break
        except Exception:
            continue
    if qt_app is None or QtCore.QCoreApplication.closingDown():
        return False
    app_thread = qt_app.thread()
    if app_thread is None:
        return False
    cur_thread = QtCore.QThread.currentThread()
    if cur_thread is not None and cur_thread == app_thread:
        cb = qt_app.clipboard() if hasattr(qt_app, "clipboard") else None
        if cb is None:
            return False
        cb.setText(text)
        return True

    done, ok, cancelled, req_lock = threading.Event(), [False], [False], threading.Lock()
    with _QT_LOCK:
        if QtCore.QCoreApplication.closingDown():
            return False
        if _QT_CLIP is None or _QT_CLIP[0] is not qt_app or _QT_CLIP[4][0]:
            if _QT_CLIP is not None:
                _QT_CLIP[4][0] = True
                _drain_pending(_QT_CLIP[3])
            ev_type = _qt_event_type(QtCore)
            if ev_type is None:
                return False
            pending = queue.Queue()
            closed = [False]

            class _ClipReceiver(QtCore.QObject):
                def customEvent(self, ev):
                    if hasattr(ev, "type") and _qt_event_id(ev.type()) != _qt_event_id(ev_type):
                        if hasattr(super(), "customEvent"):
                            super().customEvent(ev)
                        return
                    try:
                        while True:
                            value, ev_done, ev_ok, ev_cancelled, ev_lock = pending.get_nowait()
                            try:
                                with ev_lock:
                                    if not ev_cancelled[0] and not closed[0] and not QtCore.QCoreApplication.closingDown():
                                        cb = qt_app.clipboard() if hasattr(qt_app, "clipboard") else None
                                        if cb is not None:
                                            cb.setText(value)
                                            ev_ok[0] = True
                            except Exception:
                                pass
                            finally:
                                ev_done.set()
                    except queue.Empty:
                        pass

                def _cleanup(self):
                    global _QT_CLIP
                    with _QT_LOCK:
                        closed[0] = True
                        if _QT_CLIP is not None and _QT_CLIP[1] is self:
                            _QT_CLIP = None
                        _drain_pending(pending)
                    self.deleteLater()

            recv = _ClipReceiver()
            recv.moveToThread(app_thread)
            if hasattr(qt_app, "aboutToQuit"):
                conn_type = getattr(getattr(QtCore, "Qt", None), "ConnectionType", getattr(QtCore, "Qt", None))
                direct = getattr(conn_type, "DirectConnection", None) if conn_type is not None else None
                if direct is not None:
                    try:
                        qt_app.aboutToQuit.connect(recv._cleanup, direct)
                    except TypeError:
                        qt_app.aboutToQuit.connect(recv._cleanup)
                else:
                    qt_app.aboutToQuit.connect(recv._cleanup)
            _QT_CLIP = (qt_app, recv, ev_type, pending, closed)
        _, recv, ev_type, pending, closed = _QT_CLIP
        ev = _make_qt_event(QtCore, ev_type)
        pending.put((text, done, ok, cancelled, req_lock))
        try:
            QtCore.QCoreApplication.postEvent(recv, ev)
        except Exception:
            with req_lock:
                cancelled[0] = True
            return False

    if not done.wait(timeout=3):
        with req_lock:
            cancelled[0] = True
            return ok[0]
    return ok[0]


def _win32_copy(text):
    """Copy Unicode text to the Windows clipboard via Win32 ctypes."""
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    CF_UNICODETEXT = 13
    GMEM_MOVEABLE = 0x0002

    kernel32.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
    user32.OpenClipboard.argtypes = [ctypes.c_void_p]
    user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
    user32.SetClipboardData.restype = ctypes.c_void_p

    opened = False
    for _ in range(5):
        if user32.OpenClipboard(None):
            opened = True
            break
        time.sleep(0.02)
    if not opened:
        return False
    try:
        if not user32.EmptyClipboard():
            return False
        data = text.encode("utf-16le") + b"\x00\x00"
        h_mem = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
        if not h_mem:
            return False
        ptr = kernel32.GlobalLock(h_mem)
        if not ptr:
            kernel32.GlobalFree(h_mem)
            return False
        try:
            ctypes.memmove(ptr, data, len(data))
        finally:
            kernel32.GlobalUnlock(h_mem)
        if not user32.SetClipboardData(CF_UNICODETEXT, h_mem):
            kernel32.GlobalFree(h_mem)
            return False
        return True
    finally:
        user32.CloseClipboard()


def _copy_clipboard(text):
    """Copy text to the OS clipboard. Returns True on success, False otherwise."""
    if text is None:
        return False
    text = str(text)
    if sys.platform == "darwin":
        try:
            env = {k: v for k, v in os.environ.items() if k != "LC_ALL"}
            env["LC_CTYPE"] = "UTF-8"
            subprocess.run(["pbcopy"], input=text, text=True, encoding="utf-8", check=True, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
            return True
        except (OSError, UnicodeError, subprocess.SubprocessError):
            return False
    if sys.platform == "win32":
        try:
            return _win32_copy(text)
        except Exception:
            return False
    try:
        if _qt_copy(text):
            return True
    except Exception:
        pass
    cmds = []
    if os.environ.get("WAYLAND_DISPLAY"):
        if text == "":
            cmds.append((["wl-copy", "--clear"], None))
        else:
            cmds.append((["wl-copy", "--type", "text/plain;charset=utf-8"], text))
    if os.environ.get("DISPLAY"):
        cmds.append((["xclip", "-selection", "clipboard"], text))
        cmds.append((["xsel", "--clipboard", "--input"], text))
    for cmd, payload in cmds:
        if not shutil.which(cmd[0]):
            continue
        try:
            kw = {"input": payload, "text": True, "encoding": "utf-8"} if payload is not None else {"stdin": subprocess.DEVNULL}
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5, **kw)
            return True
        except (OSError, UnicodeError, subprocess.SubprocessError):
            continue
    return False


class Api:
    """Bridge exposed to the desktop viewer page. Predictions run one at a time.

    Internal attributes use a leading underscore so pywebview exposes only `predict` and `copy`.
    """

    def __init__(self, predictor, max_length=DEFAULT_MAX_LENGTH):
        self._max_length = validate_max_length(max_length)
        self._predictor = predictor
        self._state_lock = threading.Lock()
        self._predict_lock = threading.Lock()
        self._closed = False

    def copy(self, text):
        """Copy text to the native OS clipboard."""
        return _copy_clipboard(text)

    def predict(self, text, family=True, lookup=True):
        """Predict one sequence (`family=False` skips Rfam, `lookup=False` skips exact lookup)."""
        sequence = clean_sequence(text)
        with self._state_lock:
            if self._closed:
                raise RuntimeError("the desktop window is closing")
        with self._predict_lock:
            with self._state_lock:
                if self._closed:
                    raise RuntimeError("the desktop window is closing")
                predictor = self._predictor
            started = time.perf_counter()
            if predictor is None:
                from .core import RnaGo
                predictor = RnaGo()
                with self._state_lock:
                    late_close = self._closed
                    if not late_close:
                        self._predictor = predictor
                if late_close:
                    try:
                        predictor.close()
                    except Exception as e:
                        print(f"rnago: could not close predictor: {e}", file=sys.stderr)
                    raise RuntimeError("the desktop window is closing")
            try:
                record = predictor.predict(sequence.upper(), use_family=bool(family),
                                           use_lookup=bool(lookup), max_length=self._max_length)
            finally:
                with self._state_lock:
                    reap = self._closed and self._predictor is not predictor
                if reap:
                    try:
                        predictor.close()
                    except Exception as e:
                        print(f"rnago: could not close predictor: {e}", file=sys.stderr)
            with self._state_lock:
                if self._closed:
                    raise RuntimeError("the desktop window is closing")
            elapsed = round(time.perf_counter() - started, 2)
        return {**record, "seconds": elapsed}

    def _close(self, owned):
        with self._state_lock:
            self._closed = True
            predictor = self._predictor if owned else None
            if owned:
                self._predictor = None
        if predictor is not None:
            try:
                predictor.close()
            except Exception as e:
                print(f"rnago: could not close predictor: {e}", file=sys.stderr)


def run(predictor=None, max_length=DEFAULT_MAX_LENGTH):
    """Open the desktop window and block until it closes."""
    validate_max_length(max_length)
    try:
        import webview
    except ImportError:
        raise RuntimeError("desktop window requires pywebview; install it with `pip install '.[app]'`") from None
    api = Api(predictor, max_length)
    webview.create_window("rnago", url=Path(PAGE).resolve().as_uri(), js_api=api, width=1120, height=800,
                          min_size=(760, 560), text_select=True)
    try:
        webview.start()
    finally:
        api._close(owned=predictor is None)
