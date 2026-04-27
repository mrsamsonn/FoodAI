from __future__ import annotations

import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
from PIL import Image

from app import vision_state
from app.camera import read_frame_bgr
from app.database import adjust_detected_count, ensure_yolo_item_if_new, mark_removed_by_name, record_vision_frame
from app.detector import best_label_from_votes, class_hist_snapshot, detect_food_likes
from app.feedback_learn import new_stem, save_train_crop_bgr
from app.labels import is_unknown_label

_INTERVAL = float(os.environ.get("FOODAI_DETECT_INTERVAL", "0.12"))
_CONF = float(os.environ.get("FOODAI_DETECT_CONF", "0.25"))
_LOC = os.environ.get("FOODAI_AUTO_LOCATION", "pantry")
_LINE_X = float(os.environ.get("FOODAI_LINE_X", "0.5"))
_INSIDE_SIDE = os.environ.get("FOODAI_INSIDE_SIDE", "right").strip().lower()
_TRACK_MATCH_PX = float(os.environ.get("FOODAI_TRACK_MATCH_PX", "220"))
_MIN_TRACK_AGE = max(2, int(os.environ.get("FOODAI_MIN_TRACK_AGE", "2")))
_EVENT_COOLDOWN = float(os.environ.get("FOODAI_EVENT_COOLDOWN", "1.2"))
_REVIEW_LOW_CONF = float(os.environ.get("FOODAI_REVIEW_LOW_CONF", "0.38"))
_REVIEW_FAST_PX = float(os.environ.get("FOODAI_REVIEW_FAST_PX", "180"))
_MAX_LABEL_VOTES = max(3, int(os.environ.get("FOODAI_LABEL_VOTES", "8")))
_MOTION_MIN_AREA = int(os.environ.get("FOODAI_MOTION_MIN_AREA", "1200"))
_MOTION_BAND_PX = int(os.environ.get("FOODAI_MOTION_BAND_PX", "70"))
_MOTION_SHIFT_PX = float(os.environ.get("FOODAI_MOTION_SHIFT_PX", "8"))
_REVIEW_DIR = Path(__file__).resolve().parent.parent / "data" / "reviews"
_REVIEW_DIR.mkdir(parents=True, exist_ok=True)


def default_calibration() -> dict[str, Any]:
    return {
        "line_x": _LINE_X,
        "inside_side": _INSIDE_SIDE,
        "track_match_px": _TRACK_MATCH_PX,
        "min_track_age": _MIN_TRACK_AGE,
        "event_cooldown": _EVENT_COOLDOWN,
        "detect_conf": _CONF,
        "review_low_conf": _REVIEW_LOW_CONF,
        "review_fast_px": _REVIEW_FAST_PX,
    }


def _cfg(v: Dict[str, Any], key: str, fallback: Any) -> Any:
    x = v.get(key, fallback)
    return fallback if x is None else x


def _center_x(det: dict[str, Any]) -> float:
    x1, _, x2, _ = det["box"]
    return (float(x1) + float(x2)) / 2.0


def _side(cx: float, line_px: float) -> str:
    return "left" if cx < line_px else "right"


def _label_from_track(tr: dict[str, Any], d: dict[str, Any]) -> tuple[str, str, list[dict[str, Any]]]:
    votes = list(tr.get("vote_history") or [])
    if votes:
        n, y, _ = best_label_from_votes(votes)
        if y:
            return n, y, class_hist_snapshot(votes, top=3)
    return str(d.get("name", "Item")), str(d.get("id", "")), class_hist_snapshot(votes, top=3)


def _make_review_media(frame, frame_ring, box, stem: str, line_x: float, inside_side: str) -> dict[str, str]:
    gif = ""
    frames = list(frame_ring)[-8:]
    pil_frames = []
    for f in frames:
        if f is None:
            continue
        out = f.copy()
        h, w = out.shape[:2]
        if w > 480:
            s = 480 / float(w)
            out = cv2.resize(out, (480, int(h * s)))
        hh, ww = out.shape[:2]
        lx = int(max(0.05, min(0.95, float(line_x))) * ww)
        ov = out.copy()
        cv2.rectangle(ov, (0, 0), (lx, hh), (130, 70, 40), -1)
        cv2.rectangle(ov, (lx, 0), (ww, hh), (40, 110, 65), -1)
        out = cv2.addWeighted(out, 0.84, ov, 0.16, 0)
        cv2.line(out, (lx, 0), (lx, hh - 1), (255, 235, 120), 2)
        cv2.putText(out, "EXIT / OUTSIDE", (8 if inside_side == "right" else lx + 8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(out, "INSIDE / PANTRY", (lx + 8 if inside_side == "right" else 8, hh - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
        pil_frames.append(Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)))
    if pil_frames:
        name = f"{stem}.gif"
        out = _REVIEW_DIR / name
        try:
            pil_frames[0].save(out, save_all=True, append_images=pil_frames[1:], duration=160, loop=0, optimize=True)
            gif = f"/reviews/{name}"
        except OSError:
            gif = ""
    crop = save_train_crop_bgr(frame, box, stem=stem) if box else ""
    return {"gif": gif, "train_crop": crop}


def _apply_crossings(tracks, dets, frame, frame_ring, frame_w, next_id, last_evt, vision):
    now = time.time()
    line_x = float(_cfg(vision, "line_x", _LINE_X))
    inside_side = str(_cfg(vision, "inside_side", _INSIDE_SIDE)).strip().lower()
    line_px = frame_w * max(0.05, min(0.95, line_x))
    match_px = float(_cfg(vision, "track_match_px", _TRACK_MATCH_PX))
    min_age = max(2, int(_cfg(vision, "min_track_age", _MIN_TRACK_AGE)))
    cooldown = float(_cfg(vision, "event_cooldown", _EVENT_COOLDOWN))
    low_conf = float(_cfg(vision, "review_low_conf", _REVIEW_LOW_CONF))
    review_boost = float(_cfg(vision, "review_boost", 0.0))
    low_conf_eff = min(0.95, low_conf + review_boost)
    fast_px = float(_cfg(vision, "review_fast_px", _REVIEW_FAST_PX))
    for tr in tracks.values():
        tr["matched"] = False
    for d in dets:
        cx = _center_x(d)
        label_id = d["id"]
        bt, bd = None, 1e12
        for tid, tr in tracks.items():
            if tr["label_id"] != label_id:
                continue
            dd = abs(cx - float(tr["cx"]))
            if dd < bd:
                bt, bd = tid, dd
        if bt is not None and bd <= match_px:
            tr = tracks[bt]
            vh = tr.get("vote_history")
            if vh is None:
                vh = deque(maxlen=_MAX_LABEL_VOTES)
                tr["vote_history"] = vh
            vh.append((str(d.get("id", "")), str(d.get("name", "Item")), float(d.get("conf", 0.0))))
            prev = tr["side"]
            new = _side(cx, line_px)
            motion = abs(cx - float(tr["cx"]))
            conf = float(d.get("conf", 0.0))
            tr.update({"cx": cx, "age": int(tr["age"]) + 1, "side": new, "matched": True, "last_seen": now})
            if prev != new and tr["age"] >= min_age:
                dirn = "IN" if ((inside_side == "right" and prev == "left" and new == "right") or (inside_side == "left" and prev == "right" and new == "left")) else "OUT"
                lbl, yid, hist = _label_from_track(tr, d)
                unknown = is_unknown_label(lbl) or not str(yid).strip()
                if unknown:
                    k = f"__unknown__::{dirn}"
                    if now - float(last_evt.get(k, 0.0)) >= cooldown:
                        last_evt[k] = now
                        disp = "Unknown (identify in review)"
                        vision_state.add_event({"ts": round(now, 3), "direction": dirn, "name": disp, "qty": 0, "location": _LOC, "changed_inventory": False})
                        m = _make_review_media(frame, frame_ring, d.get("box"), new_stem(), line_x, inside_side)
                        vision_state.add_pending_review({"ts": round(now, 3), "direction": dirn, "name": disp, "qty": 0, "location": _LOC, "changed_inventory": False, "reasons": ["unidentified_object"], "conf": round(conf, 2), "motion_px": round(motion, 1), "snapshot": m.get("gif", ""), "train_crop": m.get("train_crop", ""), "yolo_id": yid or str(d.get("id", "")) or "unknown", "id_confusion": hist, "unknown_item": True, "suggested_name": str(d.get("name", "") or "")})
                else:
                    if now - float(last_evt.get(lbl, 0.0)) >= cooldown:
                        if dirn == "IN":
                            a = ensure_yolo_item_if_new(lbl, _LOC)
                            qty, c = adjust_detected_count(lbl, +1)
                            changed = a or c
                        else:
                            r = mark_removed_by_name(lbl)
                            qty, c = adjust_detected_count(lbl, -1)
                            changed = r or c
                        last_evt[lbl] = now
                        vision_state.add_event({"ts": round(now, 3), "direction": dirn, "name": lbl, "qty": qty, "location": _LOC, "changed_inventory": bool(changed)})
                        reasons = []
                        if conf < low_conf_eff:
                            reasons.append("low_conf")
                        if motion > fast_px:
                            reasons.append("fast_motion")
                        # If crossing happened but inventory did not change (e.g., label mismatch,
                        # qty already zero, or remove target not found), force review so user can fix.
                        if not changed:
                            reasons.append("inventory_miss")
                        if reasons:
                            m = _make_review_media(frame, frame_ring, d.get("box"), new_stem(), line_x, inside_side)
                            vision_state.add_pending_review({"ts": round(now, 3), "direction": dirn, "name": lbl, "qty": qty, "location": _LOC, "changed_inventory": bool(changed), "reasons": reasons, "conf": round(conf, 2), "motion_px": round(motion, 1), "snapshot": m.get("gif", ""), "train_crop": m.get("train_crop", ""), "yolo_id": yid or str(d.get("id", "")), "id_confusion": hist, "unknown_item": False})
        else:
            tracks[next_id] = {"label_id": label_id, "cx": cx, "age": 1, "side": _side(cx, line_px), "matched": True, "last_seen": now, "vote_history": deque([(str(d.get("id", "")), str(d.get("name", "Item")), float(d.get("conf", 0.0)))], maxlen=_MAX_LABEL_VOTES)}
            next_id += 1
    for tid in list(tracks.keys()):
        if (not tracks[tid].get("matched")) and (now - float(tracks[tid]["last_seen"]) > 2.6):
            del tracks[tid]
    return next_id


def _motion_fallback_crossing(
    frame,
    dets: list[dict[str, Any]],
    frame_ring,
    prev_gray,
    prev_motion_cx,
    last_motion_event_at: float,
    vision: Dict[str, Any],
):
    """
    Blurry/fast fallback: detect centroid shift in a band around the line.
    Emits uncertain review proposals (no immediate inventory apply).
    """
    now = time.time()
    line_x = float(_cfg(vision, "line_x", _LINE_X))
    inside_side = str(_cfg(vision, "inside_side", _INSIDE_SIDE)).strip().lower()
    cooldown = float(_cfg(vision, "event_cooldown", _EVENT_COOLDOWN))
    h, w = frame.shape[:2]
    line_px = int(max(0.05, min(0.95, line_x)) * w)
    x1 = max(0, line_px - _MOTION_BAND_PX)
    x2 = min(w, line_px + _MOTION_BAND_PX)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    if prev_gray is None:
        return gray, prev_motion_cx, last_motion_event_at

    diff = cv2.absdiff(prev_gray, gray)
    _, th = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    th = cv2.dilate(th, None, iterations=1)
    band = th[:, x1:x2]
    area = int(cv2.countNonZero(band))
    if area < _MOTION_MIN_AREA:
        return gray, prev_motion_cx, last_motion_event_at
    m = cv2.moments(band)
    if m["m00"] <= 0:
        return gray, prev_motion_cx, last_motion_event_at
    cx = float(x1) + float(m["m10"] / m["m00"])
    if prev_motion_cx is None:
        return gray, cx, last_motion_event_at
    shift = cx - float(prev_motion_cx)
    if abs(shift) < _MOTION_SHIFT_PX:
        return gray, cx, last_motion_event_at
    if now - float(last_motion_event_at) < cooldown:
        return gray, cx, last_motion_event_at

    prev_side = "left" if float(prev_motion_cx) < float(line_px) else "right"
    curr_side = "left" if float(cx) < float(line_px) else "right"
    if prev_side == curr_side:
        return gray, cx, last_motion_event_at
    dirn = "IN" if ((inside_side == "right" and prev_side == "left" and curr_side == "right") or (inside_side == "left" and prev_side == "right" and curr_side == "left")) else "OUT"

    nearest = min(dets, key=lambda d0: abs(_center_x(d0) - float(line_px))) if dets else None
    label = str((nearest or {}).get("name") or "Unknown (identify in review)")
    yid = str((nearest or {}).get("id") or "unknown")
    box = (nearest or {}).get("box")
    media = _make_review_media(frame, frame_ring, box, new_stem(), line_x, inside_side)
    evt = {"ts": round(now, 3), "direction": dirn, "name": label, "qty": 0, "location": _LOC, "changed_inventory": False}
    vision_state.add_event(evt)
    vision_state.add_pending_review(
        {
            **evt,
            "reasons": ["motion_blur_fast", "needs_review_apply"],
            "conf": 0.0,
            "motion_px": round(float(abs(shift)), 1),
            "snapshot": media.get("gif", ""),
            "train_crop": media.get("train_crop", ""),
            "yolo_id": yid,
            "id_confusion": class_hist_snapshot(
                [(str(d0.get("id", "")), str(d0.get("name", "")), float(d0.get("conf", 0.0))) for d0 in dets[:5]],
                top=3,
            )
            if dets
            else [],
            "unknown_item": is_unknown_label(label),
            "suggested_name": str((nearest or {}).get("name") or ""),
        }
    )
    return gray, cx, now


def _run(vision: Dict[str, Any]) -> None:
    stop: threading.Event = vision["stop"]
    tracks: dict[int, dict[str, Any]] = {}
    next_id = 1
    last_evt: dict[str, float] = {}
    prev_gray = None
    prev_motion_cx = None
    last_motion_event_at = 0.0
    frame_ring = deque(maxlen=10)
    while not stop.is_set():
        t0 = time.time()
        frame = read_frame_bgr(int(vision.get("camera_index", 0)))
        if frame is None:
            vision_state.set_state([], 0.0, "No frame")
            time.sleep(0.2)
            continue
        frame_ring.append(frame.copy())
        dets, err = detect_food_likes(frame, conf=float(_cfg(vision, "detect_conf", _CONF)))
        ms = (time.time() - t0) * 1000.0
        if err:
            vision_state.set_state([], ms, err)
        else:
            vision_state.set_state(dets, ms, None)
            # Adaptive review queue pressure:
            # when confidence is weak, increase low-conf review threshold;
            # when confidence improves, decay this slowly.
            mean_conf = (
                sum(float(x.get("conf", 0.0) or 0.0) for x in dets) / len(dets)
                if dets
                else 0.0
            )
            base_detect_conf = float(_cfg(vision, "detect_conf", _CONF))
            boost = float(vision.get("review_boost", 0.0))
            if mean_conf < (base_detect_conf + 0.08):
                boost = min(0.28, boost + 0.012)
            elif mean_conf > (base_detect_conf + 0.20):
                boost = max(0.0, boost - 0.010)
            else:
                boost = max(0.0, boost - 0.003)
            vision["review_boost"] = boost
            try:
                record_vision_frame(dets, ms)
            except Exception:
                pass
            next_id = _apply_crossings(tracks, dets, frame, frame_ring, frame.shape[1], next_id, last_evt, vision)
            prev_gray, prev_motion_cx, last_motion_event_at = _motion_fallback_crossing(
                frame=frame,
                dets=dets,
                frame_ring=frame_ring,
                prev_gray=prev_gray,
                prev_motion_cx=prev_motion_cx,
                last_motion_event_at=last_motion_event_at,
                vision=vision,
            )
        if stop.wait(_INTERVAL):
            break


def start_background(vision: Dict[str, Any]) -> threading.Thread:
    t = threading.Thread(target=_run, args=(vision,), name="vision", daemon=True)
    t.start()
    return t
