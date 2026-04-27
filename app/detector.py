from __future__ import annotations

import os
import threading
from collections import Counter
from typing import Any, Optional, Tuple

import numpy as np

_COCO = frozenset({"bottle", "wine glass", "cup", "bowl", "banana", "apple", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "sandwich", "fork", "knife", "spoon"})
_DISPLAY = {
    "bottle": "Bottle (drink)",
    "wine glass": "Glass",
    "cup": "Mug / cup",
    "hot dog": "Packaged / hot food",
    "pizza": "Pizza / flat food",
    "donut": "Pastry / sweet",
    "cake": "Cake / dessert",
}

_model: Any = None
_model_path: str = ""
_allowed: set[int] = set()
_lock = threading.Lock()
_IMG_SIZE = int(os.environ.get("FOODAI_IMG_SIZE", "416"))
_FAR_IMG_SIZE = int(os.environ.get("FOODAI_FAR_IMG_SIZE", "640"))
_FAR_CONF_SCALE = float(os.environ.get("FOODAI_FAR_CONF_SCALE", "0.72"))


def to_display_name(raw: str) -> str:
    k = (raw or "").lower().replace("-", " ")
    return _DISPLAY.get(k, (raw or "Unknown").replace("-", " ").title())


def _get_model() -> Any:
    global _model, _model_path, _allowed
    with _lock:
        want = (os.environ.get("FOODAI_YOLO_MODEL") or "yolov8n.pt").strip() or "yolov8n.pt"
        if _model is None or _model_path != want:
            from ultralytics import YOLO
            _model = YOLO(want)
            _model_path = want
            _allowed = {int(i) for i, n in _model.names.items() if str(n) in _COCO}
        return _model


def _iou_xyxy(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    bb = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / (aa + bb - inter)


def _dedupe_boxes(rows: list[dict[str, Any]], iou_thr: float = 0.62) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in sorted(rows, key=lambda x: float(x.get("conf", 0.0)), reverse=True):
        keep = True
        rb = [float(v) for v in r.get("box", [0, 0, 0, 0])]
        for k in out:
            if str(k.get("id", "")) != str(r.get("id", "")):
                continue
            kb = [float(v) for v in k.get("box", [0, 0, 0, 0])]
            if _iou_xyxy(rb, kb) >= iou_thr:
                keep = False
                break
        if keep:
            out.append(r)
    return out


def detect_food_likes(frame_bgr: np.ndarray, conf: float = 0.32) -> Tuple[list[dict[str, Any]], Optional[str]]:
    if frame_bgr is None or frame_bgr.size == 0:
        return [], "empty frame"
    try:
        m = _get_model()
        res = m.predict(
            frame_bgr,
            verbose=False,
            conf=conf,
            iou=0.45,
            imgsz=max(256, _IMG_SIZE),
            classes=sorted(_allowed) if _allowed else None,
            device=None,
        )[0]
    except Exception as e:
        return [], f"inference: {e}"
    out: list[dict[str, Any]] = []
    for b in res.boxes:
        cls = int(b.cls[0])
        raw = str(m.names[cls])
        if raw not in _COCO:
            continue
        out.append({"id": raw.lower(), "name": to_display_name(raw), "raw_class": raw, "conf": round(float(b.conf[0]), 2), "box": [round(float(x), 1) for x in b.xyxy[0].tolist()]})
    # Far/small-object fallback: if first pass is sparse, run a larger image size
    # with slightly lower confidence and merge detections.
    if len(out) <= 1:
        try:
            far_conf = max(0.08, float(conf) * _FAR_CONF_SCALE)
            res_far = m.predict(
                frame_bgr,
                verbose=False,
                conf=far_conf,
                iou=0.45,
                imgsz=max(_IMG_SIZE, _FAR_IMG_SIZE),
                classes=sorted(_allowed) if _allowed else None,
                device=None,
            )[0]
            far_rows: list[dict[str, Any]] = []
            for b in res_far.boxes:
                cls = int(b.cls[0])
                raw = str(m.names[cls])
                if raw not in _COCO:
                    continue
                far_rows.append(
                    {
                        "id": raw.lower(),
                        "name": to_display_name(raw),
                        "raw_class": raw,
                        "conf": round(float(b.conf[0]), 2),
                        "box": [round(float(x), 1) for x in b.xyxy[0].tolist()],
                    }
                )
            out = _dedupe_boxes(out + far_rows)
        except Exception:
            pass
    out = _dedupe_boxes(out)
    out.sort(key=lambda d: d["conf"], reverse=True)
    return out, None


def best_label_from_votes(votes: list[tuple[str, str, float]]) -> tuple[str, str, float]:
    if not votes:
        return "Unknown", "", 0.0
    w: dict[str, float] = {}
    for lid, _n, c in votes:
        w[lid] = w.get(lid, 0.0) + float(c)
    best = max(w.items(), key=lambda x: x[1])[0]
    for lid, n, c in reversed(votes):
        if lid == best:
            return n, lid, float(c)
    lid, n, c = votes[-1]
    return n, lid, float(c)


def class_hist_snapshot(votes: list[tuple[str, str, float]], top: int = 3) -> list[dict[str, Any]]:
    c = Counter()
    last: dict[str, str] = {}
    for lid, n, w in votes:
        c[lid] += float(w)
        last[lid] = n
    return [{"id": lid, "name": last.get(lid, lid), "weight": round(float(s), 3)} for lid, s in c.most_common(top)]
