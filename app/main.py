from __future__ import annotations

import threading
from datetime import date
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Form, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.camera import CAPTURES, close_camera, default_camera_index, mjpeg_frame_generator, probe_camera
from app.database import (
    add_item,
    adjust_detected_count,
    confidence_trend,
    canonicalize_item_name,
    ensure_yolo_item_if_new,
    init_db,
    last_inference_sample,
    list_active_items,
    list_class_confidence,
    list_detected_counts,
    load_vision_learn,
    mark_removed,
    mark_removed_by_name,
    save_vision_learn,
)
from app.feedback_learn import commit_training_on_yes
from app.labels import is_unknown_label
from app.vision_loop import default_calibration, start_background

APP_DIR = Path(__file__).resolve().parent
STATIC = APP_DIR.parent / "static"
TEMPLATES = APP_DIR.parent / "templates"

app = FastAPI(title="Pantry & fridge tracker")
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")
app.mount("/captures", StaticFiles(directory=str(CAPTURES)), name="captures")
app.mount("/reviews", StaticFiles(directory=str(APP_DIR.parent / "data" / "reviews")), name="reviews")
templates = Jinja2Templates(directory=str(TEMPLATES))

LOCATIONS = ("pantry", "fridge")


def _apply_saved_learn(vision: dict) -> None:
    learned = load_vision_learn()
    if not learned:
        return
    vision.update(learned)


@app.on_event("startup")
def startup() -> None:
    init_db()
    dci = default_camera_index()
    app.state.default_camera_index = dci
    app.state.vision = {"camera_index": dci, "stop": threading.Event(), **default_calibration()}
    _apply_saved_learn(app.state.vision)
    start_background(app.state.vision)


@app.on_event("shutdown")
def shutdown() -> None:
    v = getattr(app.state, "vision", None)
    if v is not None:
        v["stop"].set()
    close_camera()


def _ctx(request: Request, **extra):
    return {"request": request, "locations": LOCATIONS, **extra}


@app.get("/", response_class=HTMLResponse)
def home(request: Request, location: Optional[str] = None, warn_days: int = 7) -> HTMLResponse:
    items = list_active_items(location=location if location else None)
    v = getattr(request.app.state, "vision", None)
    dci = getattr(request.app.state, "default_camera_index", default_camera_index())
    track_idx = int(v["camera_index"]) if v else dci
    return templates.TemplateResponse("index.html", _ctx(request, items=items, filter_location=location, warn_days=warn_days, default_camera_index=track_idx, line_x=float(v.get("line_x", 0.5)) if v else 0.5, inside_side=str(v.get("inside_side", "right")) if v else "right", track_match_px=float(v.get("track_match_px", 220.0)) if v else 220.0, min_track_age=int(v.get("min_track_age", 2)) if v else 2, event_cooldown=float(v.get("event_cooldown", 1.2)) if v else 1.2, detect_conf=float(v.get("detect_conf", 0.25)) if v else 0.25, review_low_conf=float(v.get("review_low_conf", 0.38)) if v else 0.38, review_fast_px=float(v.get("review_fast_px", 180.0)) if v else 180.0, dashboard_url="/dashboard"))


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("dashboard.html", _ctx(request, dashboard_url="/dashboard"))


@app.post("/items")
def create_item(name: str = Form(...), location: str = Form(...), notes: str = Form(""), best_before: Optional[str] = Form(None)) -> RedirectResponse:
    bb = None
    if best_before and best_before.strip():
        try:
            bb = date.fromisoformat(best_before.strip())
        except ValueError:
            bb = None
    add_item(name.strip(), location, notes=notes or "", best_before=bb, source="manual")
    return RedirectResponse(url="/", status_code=303)


@app.post("/items/{item_id}/consume")
def consume_item(item_id: int) -> RedirectResponse:
    mark_removed(item_id)
    return RedirectResponse(url="/", status_code=303)


@app.get("/api/cameras")
def api_cameras(request: Request) -> dict:
    dci = getattr(request.app.state, "default_camera_index", 0)
    cams = [probe_camera(i) for i in range(3)]
    cams = [c for c in cams if c.get("ok")]
    return {"default": dci, "indices": [c["index"] for c in cams], "cameras": cams}


@app.get("/api/stream")
def api_stream(request: Request, camera: Optional[int] = Query(default=None)) -> StreamingResponse:
    v = getattr(request.app.state, "vision", None)
    idx = int(camera) if camera is not None else int(v["camera_index"]) if v else int(getattr(request.app.state, "default_camera_index", 0))
    return StreamingResponse(mjpeg_frame_generator(idx, fps=12.0), media_type="multipart/x-mixed-replace; boundary=frame", headers={"Cache-Control": "no-cache, no-store, must-revalidate", "X-Accel-Buffering": "no"})


@app.post("/api/tracking/camera")
def set_tracking_camera(request: Request, index: int = Form(...)) -> JSONResponse:
    v = getattr(request.app.state, "vision", None)
    if v is not None:
        v["camera_index"] = int(index)
    return JSONResponse({"ok": True, "index": int(index)})


@app.post("/api/tracking/calibration")
def set_tracking_calibration(request: Request, line_x: float = Form(...), inside_side: str = Form(...), track_match_px: float = Form(...), min_track_age: int = Form(...), event_cooldown: float = Form(...), detect_conf: float = Form(...), review_low_conf: float = Form(...), review_fast_px: float = Form(...)) -> JSONResponse:
    v = getattr(request.app.state, "vision", None)
    if v is None:
        return JSONResponse({"ok": False, "error": "vision state unavailable"}, status_code=500)
    v["line_x"] = max(0.05, min(0.95, float(line_x)))
    v["inside_side"] = "left" if str(inside_side).lower().strip() == "left" else "right"
    v["track_match_px"] = max(20.0, min(400.0, float(track_match_px)))
    v["min_track_age"] = max(2, min(20, int(min_track_age)))
    v["event_cooldown"] = max(0.1, min(10.0, float(event_cooldown)))
    v["detect_conf"] = max(0.05, min(0.95, float(detect_conf)))
    v["review_low_conf"] = max(0.05, min(0.99, float(review_low_conf)))
    v["review_fast_px"] = max(20.0, min(500.0, float(review_fast_px)))
    save_vision_learn(v)
    return JSONResponse({"ok": True, "calibration": {k: v[k] for k in ["line_x", "inside_side", "track_match_px", "min_track_age", "event_cooldown", "detect_conf", "review_low_conf", "review_fast_px"]}})


@app.get("/api/vision")
def api_vision(request: Request, location: Optional[str] = None) -> dict:
    from app import vision_state

    dets, ms, err = vision_state.snapshot()
    per_class = list_class_confidence()[:30]
    by = {x["yolo_id"]: x for x in per_class}
    dets2 = []
    for d in dets:
        r = dict(d)
        em = by.get(str(d.get("id", "")).strip() or "?")
        if em:
            r["ema_conf"] = em.get("ema_conf")
            r["n_ema"] = em.get("n", 0)
        dets2.append(r)
    v = getattr(request.app.state, "vision", None)
    return {
        "detections": dets2,
        "inference_ms": round(ms, 1),
        "error": err,
        "camera_index": int(v["camera_index"]) if v else 0,
        "events": vision_state.recent_events(),
        "pending_reviews": vision_state.pending_reviews(),
        "feedback": vision_state.feedback_summary(),
        "counts": list_detected_counts(),
        "ai_metrics": {"per_class_ema": per_class, "trend_24h": confidence_trend(24.0), "last_sample": last_inference_sample()},
        "items": [{"id": i.id, "name": i.name, "location": i.location, "notes": i.notes, "age_days": i.age_days, "best_before": i.best_before.isoformat() if i.best_before else None, "source": i.source} for i in list_active_items(location=location if location else None)],
        "calibration": {"line_x": float(v.get("line_x", 0.5)) if v else 0.5, "inside_side": str(v.get("inside_side", "right")) if v else "right", "track_match_px": float(v.get("track_match_px", 220.0)) if v else 220.0, "min_track_age": int(v.get("min_track_age", 2)) if v else 2, "event_cooldown": float(v.get("event_cooldown", 1.2)) if v else 1.2, "detect_conf": float(v.get("detect_conf", 0.25)) if v else 0.25, "review_low_conf": float(v.get("review_low_conf", 0.38)) if v else 0.38, "review_fast_px": float(v.get("review_fast_px", 180.0)) if v else 180.0},
    }


@app.get("/api/dashboard")
def api_dashboard() -> dict:
    from app import vision_state
    return vision_state.dashboard_snapshot()


@app.post("/api/review/{review_id}")
def review_event(
    review_id: int,
    correct: bool = Form(...),
    name_override: str = Form(""),
    direction_correct: Optional[bool] = Form(None),
    class_correct: Optional[bool] = Form(None),
) -> JSONResponse:
    from app import vision_state

    meta = vision_state.peek_pending(review_id)
    if meta is None:
        return JSONResponse({"ok": False, "error": "review not found or already resolved"}, status_code=404)
    name = str(meta.get("name", "")).strip()
    direction = str(meta.get("direction", "")).upper()
    location = str(meta.get("location", "pantry") or "pantry")
    changed = bool(meta.get("changed_inventory", False))
    reasons = list(meta.get("reasons", []))
    unknown = bool(meta.get("unknown_item", False))
    override = (name_override or "").strip()
    suggested = str(meta.get("suggested_name", "") or "").strip()
    # If old clients only send `correct`, treat as both decisions.
    if direction_correct is None and class_correct is None:
        dir_sub = bool(correct)
        cls_sub = bool(correct)
    else:
        dir_sub = direction_correct
        cls_sub = class_correct

    # validate only when classification is being answered now
    if cls_sub is True:
        if unknown and not (override or suggested):
            return JSONResponse({"ok": False, "error": "Name this item before confirming classification."}, status_code=400)
        candidate = override or (suggested if unknown else name)
        candidate = canonicalize_item_name(candidate)
        if is_unknown_label(candidate):
            return JSONResponse({"ok": False, "error": "Use a real item name."}, status_code=400)
    elif cls_sub is False and not override:
        return JSONResponse({"ok": False, "error": "Provide corrected item name when classification is No."}, status_code=400)

    def _apply_move(lbl: str, dirn: str) -> tuple[int, bool]:
        if dirn == "IN":
            a = ensure_yolo_item_if_new(lbl, location)
            qty2, c2 = adjust_detected_count(lbl, +1)
            return qty2, bool(a or c2)
        r2 = mark_removed_by_name(lbl)
        qty2, c2 = adjust_detected_count(lbl, -1)
        return qty2, bool(r2 or c2)

    def _undo_move(lbl: str, dirn: str) -> tuple[int, bool]:
        if dirn == "IN":
            r2 = mark_removed_by_name(lbl)
            qty2, c2 = adjust_detected_count(lbl, -1)
            return qty2, bool(r2 or c2)
        a = ensure_yolo_item_if_new(lbl, location)
        qty2, c2 = adjust_detected_count(lbl, +1)
        return qty2, bool(a or c2)

    # persist partial decisions
    resolved_candidate = ""
    if cls_sub is True:
        resolved_candidate = canonicalize_item_name(override or (suggested if unknown else name))
    elif cls_sub is False:
        resolved_candidate = canonicalize_item_name(override)
    upd = vision_state.apply_review_decisions(
        review_id,
        direction_correct=dir_sub,
        class_correct=cls_sub,
        resolved_name=resolved_candidate,
    )
    if upd is None:
        return JSONResponse({"ok": False, "error": "review not found or already resolved"}, status_code=404)

    # if still pending, return without removing queue item
    if str(upd.get("status")) == "pending":
        return JSONResponse({"ok": True, "review": upd, "pending": True})

    dir_ok = str(upd.get("direction_status", "pending")) == "yes"
    cls_ok = str(upd.get("class_status", "pending")) == "yes"
    effective = str(upd.get("resolved_name") or name or "").strip() or name

    if name and direction in {"IN", "OUT"}:
        if (not dir_ok) and changed:
            if direction == "IN":
                mark_removed_by_name(name)
                qty, _ = adjust_detected_count(name, -1)
            else:
                ensure_yolo_item_if_new(name, location)
                qty, _ = adjust_detected_count(name, +1)
            vision_state.add_event({"ts": meta.get("ts"), "direction": f"UNDO-{direction}", "name": name, "qty": qty, "location": location, "changed_inventory": True})
        elif dir_ok and changed:
            # Movement already applied; if classification corrected, rename effect.
            if cls_ok and effective and effective.lower() != name.lower():
                _undo_move(name, direction)
                qty, did = _apply_move(effective, direction)
                vision_state.add_event({"ts": meta.get("ts"), "direction": f"RECLASS-{direction}", "name": effective, "qty": qty, "location": location, "changed_inventory": bool(did)})
            else:
                qty, did = adjust_detected_count(name, 0)
                vision_state.add_event({"ts": meta.get("ts"), "direction": f"KEEP-{direction}", "name": name, "qty": qty, "location": location, "changed_inventory": bool(did)})
        elif dir_ok and (not changed):
            target = effective if cls_ok else name
            qty, did = _apply_move(target, direction)
            vision_state.add_event({"ts": meta.get("ts"), "direction": f"APPLY-{direction}", "name": target, "qty": qty, "location": location, "changed_inventory": bool(did)})

    tr = commit_training_on_yes(str(meta.get("train_crop", "") or ""), str(meta.get("yolo_id", "") or ""), effective) if (dir_ok and cls_ok) else {"kept": False}
    vision_state.record_feedback(name=effective or name, direction=f"{direction}:DIR", correct=dir_ok)
    vision_state.record_feedback(name=effective or name, direction=f"{direction}:CLS", correct=cls_ok)
    v = getattr(app.state, "vision", None)
    if v is not None and dir_ok:
        if "low_conf" in reasons:
            v["detect_conf"] = max(0.05, float(v.get("detect_conf", 0.25)) - 0.01)
            v["review_low_conf"] = max(0.08, float(v.get("review_low_conf", 0.38)) - 0.005)
        if "fast_motion" in reasons or "motion_blur_fast" in reasons:
            v["track_match_px"] = min(400.0, float(v.get("track_match_px", 220.0)) + 8.0)
            v["review_fast_px"] = min(500.0, float(v.get("review_fast_px", 180.0)) + 4.0)
    if v is not None and (not dir_ok):
        v["detect_conf"] = min(0.55, float(v.get("detect_conf", 0.25)) + 0.006)
        v["review_low_conf"] = min(0.65, float(v.get("review_low_conf", 0.38)) + 0.008)
    if v is not None:
        save_vision_learn(v)
    return JSONResponse({"ok": True, "review": upd, "correct": bool(dir_ok and cls_ok), "direction_correct": dir_ok, "class_correct": cls_ok, "training": tr, "resolved_name": effective})


@app.post("/api/review/{review_id}/expire")
def expire_review(review_id: int) -> JSONResponse:
    from app import vision_state
    r = vision_state.expire_review(review_id)
    if r is None:
        return JSONResponse({"ok": False, "error": "review not found"}, status_code=404)
    return JSONResponse({"ok": True, "review": r})


@app.get("/api/inventory")
def api_inventory(location: Optional[str] = None) -> dict:
    items = list_active_items(location=location if location else None)
    return {"items": [{"id": i.id, "name": i.name, "location": i.location, "notes": i.notes, "age_days": i.age_days, "best_before": i.best_before.isoformat() if i.best_before else None, "source": i.source, "added_at": i.added_at.isoformat()} for i in items], "counts": list_detected_counts()}


def run() -> None:
    import uvicorn
    uvicorn.run("app.main:app", host="127.0.0.1", port=8765, reload=True)
