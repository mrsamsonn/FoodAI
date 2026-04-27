from __future__ import annotations

import os
import platform
import threading
import time
from pathlib import Path
from typing import Optional

import cv2

CAPTURES = Path(__file__).resolve().parent.parent / "data" / "captures"
CAPTURES.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

_cap: Optional[cv2.VideoCapture] = None
_cap_idx: Optional[int] = None
_lock = threading.RLock()


def _backend() -> int:
    s = platform.system().lower()
    if "darwin" in s:
        return cv2.CAP_AVFOUNDATION
    if "linux" in s:
        return cv2.CAP_V4L2
    return cv2.CAP_ANY


def probe_camera(index: int) -> dict:
    cap = cv2.VideoCapture(index, _backend())
    ok, fr = cap.read()
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return {"index": index, "ok": bool(ok and fr is not None), "width": w, "height": h}


def default_camera_index() -> int:
    env = os.environ.get("FOODAI_CAMERA_INDEX")
    if env and env.isdigit():
        return int(env)
    return 0


def ensure_camera(index: int) -> Optional[cv2.VideoCapture]:
    global _cap, _cap_idx
    with _lock:
        if _cap is not None and _cap_idx == index and _cap.isOpened():
            return _cap
        if _cap is not None:
            _cap.release()
        _cap = cv2.VideoCapture(index, _backend())
        _cap_idx = index
        return _cap if _cap.isOpened() else None


def close_camera() -> None:
    global _cap, _cap_idx
    with _lock:
        if _cap is not None:
            _cap.release()
        _cap = None
        _cap_idx = None


def read_frame_bgr(index: int) -> Optional[any]:
    with _lock:
        cap = ensure_camera(index)
        if cap is None:
            return None
        ok, f = cap.read()
        return f if ok else None


def mjpeg_frame_generator(index: int, fps: float = 12.0):
    delay = max(0.01, 1.0 / max(1.0, fps))
    while True:
        frame = read_frame_bgr(index)
        if frame is None:
            time.sleep(0.1)
            continue
        ok, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            time.sleep(delay)
            continue
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n")
        time.sleep(delay)
