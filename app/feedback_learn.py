from __future__ import annotations

from hashlib import sha1
from pathlib import Path
from typing import Any, Optional
import shutil
from uuid import uuid4

import cv2
import numpy as np

REVIEW_DIR = Path(__file__).resolve().parent.parent / "data" / "reviews"
FEEDBACK_KEEP = Path(__file__).resolve().parent.parent / "data" / "feedback" / "keep"
MAX_TRAIN_PER_CLASS = 25
MAX_TRAIN_TOTAL = 400


def new_stem() -> str:
    return f"review_{uuid4().hex[:10]}"


def path_from_url(url: Optional[str]) -> Optional[Path]:
    if not url or not str(url).startswith("/reviews/"):
        return None
    return REVIEW_DIR / Path(url).name


def save_train_crop_bgr(frame_bgr: np.ndarray, box: Optional[list[float]], stem: str) -> str:
    if frame_bgr is None or not box or len(box) < 4:
        return ""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    x1, x2 = max(0, int(x1)), min(w - 1, int(x2))
    y1, y2 = max(0, int(y1)), min(h - 1, int(y2))
    if x2 <= x1 or y2 <= y1:
        return ""
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return ""
    m = max(crop.shape[:2])
    if m > 128:
        s = 128.0 / float(m)
        crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)))
    out = REVIEW_DIR / f"{stem}_c.jpg"
    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        return ""
    out.write_bytes(buf.tobytes())
    return f"/reviews/{out.name}"


def delete_pending_crop(path: Optional[str]) -> None:
    p = path_from_url(path)
    if p and p.is_file():
        try:
            p.unlink()
        except OSError:
            pass


def _count_keep() -> int:
    FEEDBACK_KEEP.mkdir(parents=True, exist_ok=True)
    return sum(1 for p in FEEDBACK_KEEP.rglob("*.jpg") if p.is_file())


def _trim() -> None:
    files = sorted([p for p in FEEDBACK_KEEP.rglob("*.jpg") if p.is_file()], key=lambda p: p.stat().st_mtime)
    while len(files) > MAX_TRAIN_TOTAL:
        p = files.pop(0)
        try:
            p.unlink()
        except OSError:
            pass


def commit_training_on_yes(train_crop: Optional[str], yolo_id: str, display_name: str) -> dict[str, Any]:
    p = path_from_url(train_crop)
    if p is None or not p.is_file():
        return {"kept": False, "path": None, "total_files": _count_keep()}
    cls = (yolo_id or "item").strip().lower().replace(" ", "_")
    d = FEEDBACK_KEEP / cls
    d.mkdir(parents=True, exist_ok=True)
    h = sha1(f"{p.name}:{display_name}:{p.stat().st_mtime_ns}".encode()).hexdigest()[:12]
    out = d / f"{h}.jpg"
    try:
        shutil.copy2(p, out)
    except OSError:
        return {"kept": False, "path": None, "total_files": _count_keep()}
    try:
        p.unlink()
    except OSError:
        pass
    cls_files = sorted([x for x in d.glob("*.jpg") if x.is_file()], key=lambda x: x.stat().st_mtime)
    while len(cls_files) > MAX_TRAIN_PER_CLASS:
        q = cls_files.pop(0)
        try:
            q.unlink()
        except OSError:
            pass
    _trim()
    return {"kept": True, "path": str(out), "total_files": _count_keep()}


def training_stats() -> dict[str, Any]:
    return {"keep_files": _count_keep(), "max_total": MAX_TRAIN_TOTAL, "max_per_class": MAX_TRAIN_PER_CLASS, "dir": "data/feedback/keep"}
