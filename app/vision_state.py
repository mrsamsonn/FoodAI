from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Optional

_lock = threading.Lock()
_last: list[dict[str, Any]] = []
_error: Optional[str] = None
_ms: float = 0.0
_events: list[dict[str, Any]] = []
_pending_reviews: list[dict[str, Any]] = []
_feedback: dict[str, dict[str, int]] = {}
_next_review_id = 1
_review_dir = Path(__file__).resolve().parent.parent / "data" / "reviews"
_review_dir.mkdir(parents=True, exist_ok=True)
_max_review_files = 120


def _delete(path: Optional[str]) -> None:
    if not path:
        return
    p = _review_dir / Path(path).name
    try:
        if p.is_file():
            p.unlink()
    except OSError:
        pass


def _trim() -> None:
    files = sorted([*list(_review_dir.glob("*.jpg")), *list(_review_dir.glob("*.jpeg")), *list(_review_dir.glob("*.gif"))], key=lambda p: p.stat().st_mtime, reverse=True)
    for p in files[_max_review_files:]:
        try:
            p.unlink()
        except OSError:
            pass


def set_state(detections: list[dict[str, Any]], inference_ms: float, error: Optional[str]) -> None:
    global _last, _ms, _error
    with _lock:
        _last = list(detections)
        _ms = float(inference_ms)
        _error = error


def snapshot() -> tuple[list[dict[str, Any]], float, Optional[str]]:
    with _lock:
        return list(_last), _ms, _error


def add_event(evt: dict[str, Any], keep: int = 20) -> None:
    global _events
    with _lock:
        _events = [evt, *_events][:keep]


def recent_events() -> list[dict[str, Any]]:
    with _lock:
        return list(_events)


def add_pending_review(evt: dict[str, Any], keep: int = 30) -> dict[str, Any]:
    global _pending_reviews, _next_review_id
    with _lock:
        r = {
            "id": _next_review_id,
            "ts": evt.get("ts"),
            "direction": evt.get("direction"),
            "name": evt.get("name"),
            "qty": evt.get("qty"),
            "location": evt.get("location", "pantry"),
            "changed_inventory": bool(evt.get("changed_inventory", False)),
            "reasons": list(evt.get("reasons", [])),
            "conf": evt.get("conf"),
            "motion_px": evt.get("motion_px"),
            "snapshot": evt.get("snapshot"),
            "train_crop": evt.get("train_crop", ""),
            "yolo_id": evt.get("yolo_id", ""),
            "id_confusion": list(evt.get("id_confusion", [])),
            "unknown_item": bool(evt.get("unknown_item", False)),
            "suggested_name": (evt.get("suggested_name") or "").strip(),
            "direction_status": "pending",
            "class_status": "pending",
            "resolved_name": "",
            "status": "pending",
        }
        _next_review_id += 1
        _pending_reviews = [r, *_pending_reviews][:keep]
        _trim()
        return dict(r)


def pending_reviews() -> list[dict[str, Any]]:
    with _lock:
        return [x for x in _pending_reviews if x.get("status") == "pending"]


def peek_pending(review_id: int) -> Optional[dict[str, Any]]:
    with _lock:
        for r in _pending_reviews:
            if int(r.get("id", -1)) == int(review_id) and r.get("status") == "pending":
                return dict(r)
    return None


def resolve_review(review_id: int, correct: bool) -> Optional[dict[str, Any]]:
    with _lock:
        for r in _pending_reviews:
            if int(r.get("id", -1)) != int(review_id):
                continue
            if r.get("status") != "pending":
                return None
            r["status"] = "yes" if correct else "no"
            _delete(r.get("snapshot"))
            _delete(r.get("train_crop"))
            return dict(r)
    return None


def apply_review_decisions(
    review_id: int,
    direction_correct: Optional[bool] = None,
    class_correct: Optional[bool] = None,
    resolved_name: str = "",
) -> Optional[dict[str, Any]]:
    """
    Update direction/class decisions independently.
    Finalize only when BOTH are no longer pending.
    """
    rn = (resolved_name or "").strip()
    with _lock:
        for r in _pending_reviews:
            if int(r.get("id", -1)) != int(review_id):
                continue
            if r.get("status") != "pending":
                return None
            if direction_correct is not None:
                r["direction_status"] = "yes" if bool(direction_correct) else "no"
            if class_correct is not None:
                r["class_status"] = "yes" if bool(class_correct) else "no"
            if rn:
                r["resolved_name"] = rn
            ds = str(r.get("direction_status", "pending"))
            cs = str(r.get("class_status", "pending"))
            if ds != "pending" and cs != "pending":
                r["status"] = "yes" if (ds == "yes" and cs == "yes") else "no"
                _delete(r.get("snapshot"))
                _delete(r.get("train_crop"))
            return dict(r)
    return None


def expire_review(review_id: int) -> Optional[dict[str, Any]]:
    with _lock:
        for r in _pending_reviews:
            if int(r.get("id", -1)) != int(review_id):
                continue
            if r.get("status") != "pending":
                return None
            r["status"] = "expired"
            _delete(r.get("snapshot"))
            _delete(r.get("train_crop"))
            return dict(r)
    return None


def record_feedback(name: str, direction: str, correct: bool) -> None:
    key = f"{(name or '').strip().lower()}::{(direction or '').strip().upper()}"
    bucket = "yes" if correct else "no"
    with _lock:
        _feedback.setdefault(key, {"yes": 0, "no": 0})
        _feedback[key][bucket] += 1


def feedback_summary() -> list[dict[str, Any]]:
    with _lock:
        out = []
        for k, c in _feedback.items():
            n, d = k.split("::", 1)
            out.append({"name": n.title(), "direction": d, "yes": c["yes"], "no": c["no"]})
        out.sort(key=lambda x: (-(x["yes"] + x["no"]), x["name"]))
        return out


def dashboard_snapshot() -> dict[str, Any]:
    from app.database import confidence_trend, last_inference_sample, list_class_confidence, list_metrics_timeseries, load_vision_learn
    from app.feedback_learn import training_stats

    with _lock:
        pending = [r for r in _pending_reviews if r.get("status") == "pending"]
        resolved = [r for r in _pending_reviews if r.get("status") in {"yes", "no"}]
        yes = sum(1 for r in resolved if r.get("status") == "yes")
        no = sum(1 for r in resolved if r.get("status") == "no")
        total = yes + no
        acceptance = (yes / total * 100.0) if total else 0.0
        n_unknown = sum(1 for r in pending if r.get("unknown_item"))
        direction_queue = [r for r in pending if r.get("direction_status", "pending") == "pending"]
        class_queue = [r for r in pending if r.get("class_status", "pending") == "pending"]
        return {
            "inference_ms": round(_ms, 1),
            "pending_reviews_count": len(pending),
            "pending_direction_count": len(direction_queue),
            "pending_class_count": len(class_queue),
            "unknown_pending": n_unknown,
            "resolved_reviews": total,
            "acceptance_pct": round(acceptance, 1),
            "uncertain_rate_recent_pct": round((100.0 * len(pending) / max(1, len(_events))) if _events else 0.0, 1),
            "events_recent": len(_events[:20]),
            "by_reason": [],
            "needs_improvement": [
                f"{len(pending)} pending reviews" if pending else "No major issues detected"
            ],
            "review_queue": [dict(x) for x in pending[:30]],
            "review_queue_direction": [dict(x) for x in direction_queue[:30]],
            "review_queue_classification": [dict(x) for x in class_queue[:30]],
            "training": {**training_stats(), "learned_calibration": load_vision_learn()},
            "per_class_confidence": list_class_confidence()[:35],
            "timeseries_48h": list_metrics_timeseries(48.0),
            "confidence_trend_24h": confidence_trend(24.0),
            "last_metric_sample": last_inference_sample(),
        }
