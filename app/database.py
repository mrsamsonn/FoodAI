from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Optional

from app.labels import is_unknown_label

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "pantry.db"


@dataclass
class Item:
    id: int
    name: str
    location: str
    added_at: datetime
    removed_at: Optional[datetime]
    notes: str
    photo_path: Optional[str]
    best_before: Optional[date]
    source: str

    @property
    def age_days(self) -> int:
        return ((self.removed_at or datetime.now()) - self.added_at).days


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_PATH, check_same_thread=False)
    c.row_factory = sqlite3.Row
    return c


def init_db() -> None:
    with get_connection() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS items (id INTEGER PRIMARY KEY AUTOINCREMENT,name TEXT NOT NULL,location TEXT NOT NULL,added_at TEXT NOT NULL,removed_at TEXT,notes TEXT DEFAULT '',photo_path TEXT,best_before TEXT,source TEXT NOT NULL DEFAULT 'manual')""")
        c.execute("""CREATE TABLE IF NOT EXISTS detected_counts (name TEXT PRIMARY KEY,qty INTEGER NOT NULL DEFAULT 0,updated_at TEXT NOT NULL)""")
        c.execute("""CREATE TABLE IF NOT EXISTS vision_learn (id INTEGER PRIMARY KEY CHECK (id=1),json TEXT NOT NULL)""")
        c.execute("""CREATE TABLE IF NOT EXISTS class_confidence (yolo_id TEXT PRIMARY KEY,display_name TEXT NOT NULL,ema_conf REAL NOT NULL,sample_count INTEGER NOT NULL DEFAULT 0,updated_at TEXT NOT NULL)""")
        c.execute("""CREATE TABLE IF NOT EXISTS ai_metrics_ts (id INTEGER PRIMARY KEY AUTOINCREMENT,ts TEXT NOT NULL,mean_conf REAL,n_dets INTEGER,inference_ms REAL)""")
        c.execute("CREATE INDEX IF NOT EXISTS idx_ai_metrics_ts ON ai_metrics_ts (ts)")
        c.commit()


@contextmanager
def db() -> sqlite3.Connection:
    c = get_connection()
    try:
        yield c
    finally:
        c.close()


def row_to_item(r: sqlite3.Row) -> Item:
    return Item(
        id=int(r["id"]),
        name=r["name"],
        location=r["location"],
        added_at=datetime.fromisoformat(r["added_at"]),
        removed_at=datetime.fromisoformat(r["removed_at"]) if r["removed_at"] else None,
        notes=r["notes"] or "",
        photo_path=r["photo_path"],
        best_before=date.fromisoformat(r["best_before"]) if r["best_before"] else None,
        source=str(r["source"] or "manual"),
    )


def list_active_items(location: Optional[str] = None) -> list[Item]:
    init_db()
    q = "SELECT * FROM items WHERE removed_at IS NULL"
    a: list[Any] = []
    if location:
        q += " AND location = ?"
        a.append(location)
    q += " ORDER BY added_at ASC"
    with db() as c:
        return [row_to_item(x) for x in c.execute(q, a).fetchall()]


def add_item(name: str, location: str, notes: str = "", photo_path: Optional[str] = None, best_before: Optional[date] = None, source: str = "manual") -> int:
    init_db()
    now = datetime.now().isoformat(timespec="seconds")
    bb = best_before.isoformat() if best_before else None
    with db() as c:
        cur = c.execute("INSERT INTO items (name,location,added_at,notes,photo_path,best_before,source) VALUES (?,?,?,?,?,?,?)", (name.strip(), location, now, notes, photo_path, bb, source))
        c.commit()
        return int(cur.lastrowid)


def ensure_yolo_item_if_new(display_name: str, location: str) -> bool:
    n = display_name.strip()
    if not n or is_unknown_label(n):
        return False
    add_item(n, location, notes="detected", source="yolo")
    return True


def mark_removed_by_name(display_name: str) -> bool:
    n = display_name.strip()
    if not n:
        return False
    init_db()
    now = datetime.now().isoformat(timespec="seconds")
    with db() as c:
        r = c.execute("SELECT id FROM items WHERE removed_at IS NULL AND lower(name)=lower(?) ORDER BY added_at ASC LIMIT 1", (n,)).fetchone()
        if not r:
            return False
        c.execute("UPDATE items SET removed_at=? WHERE id=? AND removed_at IS NULL", (now, int(r["id"])))
        c.commit()
        return True


def mark_removed(item_id: int) -> None:
    init_db()
    now = datetime.now().isoformat(timespec="seconds")
    with db() as c:
        c.execute("UPDATE items SET removed_at=? WHERE id=? AND removed_at IS NULL", (now, item_id))
        c.commit()


def adjust_detected_count(display_name: str, delta: int) -> tuple[int, bool]:
    n = display_name.strip()
    if not n:
        return 0, False
    if int(delta) > 0 and is_unknown_label(n):
        return 0, False
    init_db()
    now = datetime.now().isoformat(timespec="seconds")
    with db() as c:
        r = c.execute("SELECT qty FROM detected_counts WHERE lower(name)=lower(?)", (n,)).fetchone()
        old = int(r["qty"]) if r else 0
        new = max(0, old + int(delta))
        changed = new != old
        if r:
            c.execute("UPDATE detected_counts SET qty=?,updated_at=? WHERE lower(name)=lower(?)", (new, now, n))
        else:
            c.execute("INSERT INTO detected_counts (name,qty,updated_at) VALUES (?,?,?)", (n, new, now))
        c.commit()
        return new, changed


def list_detected_counts() -> list[dict[str, Any]]:
    init_db()
    with db() as c:
        rows = c.execute("SELECT name,qty,updated_at FROM detected_counts ORDER BY qty DESC,name ASC").fetchall()
    out = [{"name": r["name"], "qty": int(r["qty"]), "updated_at": r["updated_at"]} for r in rows]
    return [x for x in out if not is_unknown_label(x["name"])]


def list_known_item_names(limit: int = 300) -> list[str]:
    """Known labels seen in inventory/counts, ordered by frequency."""
    init_db()
    with db() as c:
        rows = c.execute(
            """
            SELECT name, count(*) as n
            FROM items
            WHERE removed_at IS NULL
            GROUP BY lower(name)
            ORDER BY n DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
        rows2 = c.execute(
            """
            SELECT name, qty
            FROM detected_counts
            WHERE qty > 0
            ORDER BY qty DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    names = [str(r["name"]).strip() for r in rows if str(r["name"]).strip()]
    for r in rows2:
        n = str(r["name"]).strip()
        if n and n.lower() not in {x.lower() for x in names}:
            names.append(n)
    return names


def _tokens(s: str) -> set[str]:
    import re

    return {x for x in re.findall(r"[a-z0-9]+", (s or "").lower()) if x}


def canonicalize_item_name(raw_name: str) -> str:
    """
    Map free-text review labels to existing inventory labels when possible.
    Example: "water bottle" -> existing "Bottle (drink)" if present.
    """
    raw = (raw_name or "").strip()
    if not raw:
        return raw
    low = raw.lower()
    known = list_known_item_names()
    known_by_l = {k.lower(): k for k in known}
    if low in known_by_l:
        return known_by_l[low]

    # First-pass keyword aliases to common shelf labels.
    alias_targets = [
        ("bottle", ("water bottle", "drink bottle", "bottle", "soda bottle", "juice bottle")),
        ("milk", ("milk", "milk carton")),
        ("egg", ("eggs", "egg carton", "egg")),
        ("apple", ("apples", "apple")),
        ("banana", ("bananas", "banana")),
        ("orange", ("oranges", "orange")),
        ("broccoli", ("broccoli",)),
        ("carrot", ("carrots", "carrot")),
        ("bread", ("bread", "loaf")),
        ("yogurt", ("yogurt", "yoghurt")),
        ("cheese", ("cheese",)),
    ]
    for target, aliases in alias_targets:
        if any(a in low for a in aliases):
            # pick existing name containing target token if available
            for k in known:
                if target in k.lower():
                    return k
            return raw.title()

    # Fuzzy token overlap against known names.
    rt = _tokens(low)
    if not rt:
        return raw
    best_name = raw
    best_score = 0.0
    for k in known:
        kt = _tokens(k)
        if not kt:
            continue
        inter = len(rt & kt)
        if inter <= 0:
            continue
        score = inter / float(len(rt | kt))
        if score > best_score:
            best_score = score
            best_name = k
    if best_score >= 0.34:
        return best_name
    return raw


_LEARN_KEYS = ("line_x", "inside_side", "track_match_px", "min_track_age", "event_cooldown", "detect_conf", "review_low_conf", "review_fast_px")


def load_vision_learn() -> dict[str, Any]:
    init_db()
    with db() as c:
        r = c.execute("SELECT json FROM vision_learn WHERE id=1").fetchone()
    if not r:
        return {}
    try:
        d = json.loads(str(r[0]))
        return {k: d[k] for k in _LEARN_KEYS if k in d}
    except Exception:
        return {}


def save_vision_learn(vision: dict[str, Any]) -> None:
    init_db()
    b = json.dumps({k: vision[k] for k in _LEARN_KEYS if k in vision}, separators=(",", ":"), sort_keys=True)
    with db() as c:
        c.execute("REPLACE INTO vision_learn (id,json) VALUES (1,?)", (b,))
        c.commit()


_EMA_ALPHA = 0.12
_LOG_INTERVAL_S = 40.0
_MAX_METRIC_ROWS = 5000
_last_metrics_log_ts: float = 0.0


def record_vision_frame(dets: list[dict], inference_ms: float) -> None:
    global _last_metrics_log_ts
    init_db()
    now = datetime.now().isoformat(timespec="seconds")
    wall = time.time()
    with db() as c:
        for d in dets:
            yid = str(d.get("id", "?")).strip() or "?"
            nm = str(d.get("name", yid)).strip() or yid
            cf = float(d.get("conf", 0.0) or 0.0)
            r = c.execute("SELECT ema_conf,sample_count FROM class_confidence WHERE yolo_id=?", (yid,)).fetchone()
            if not r:
                c.execute("INSERT INTO class_confidence (yolo_id,display_name,ema_conf,sample_count,updated_at) VALUES (?,?,?,?,?)", (yid, nm, cf, 1, now))
            else:
                ema = float(r["ema_conf"]) * (1 - _EMA_ALPHA) + cf * _EMA_ALPHA
                n = int(r["sample_count"]) + 1
                c.execute("UPDATE class_confidence SET display_name=?,ema_conf=?,sample_count=?,updated_at=? WHERE yolo_id=?", (nm, ema, n, now, yid))
        if wall - _last_metrics_log_ts >= _LOG_INTERVAL_S:
            _last_metrics_log_ts = wall
            mean = (sum(float(x.get("conf", 0) or 0) for x in dets) / len(dets)) if dets else None
            c.execute("INSERT INTO ai_metrics_ts (ts,mean_conf,n_dets,inference_ms) VALUES (?,?,?,?)", (now, mean, len(dets), float(inference_ms)))
        c.commit()
    _prune_metrics_rows()


def _prune_metrics_rows() -> None:
    with db() as c:
        n = int(c.execute("SELECT COUNT(*) FROM ai_metrics_ts").fetchone()[0])
        if n > _MAX_METRIC_ROWS:
            c.execute("DELETE FROM ai_metrics_ts WHERE id IN (SELECT id FROM ai_metrics_ts ORDER BY ts ASC LIMIT ?)", (n - _MAX_METRIC_ROWS,))
            c.commit()


def list_class_confidence() -> list[dict[str, Any]]:
    init_db()
    with db() as c:
        rows = c.execute("SELECT yolo_id,display_name,ema_conf,sample_count,updated_at FROM class_confidence ORDER BY ema_conf DESC,sample_count DESC").fetchall()
    return [{"yolo_id": r["yolo_id"], "name": r["display_name"], "ema_conf": round(float(r["ema_conf"]), 3), "n": int(r["sample_count"]), "updated_at": r["updated_at"]} for r in rows]


def list_metrics_timeseries(hours: float = 48.0) -> list[dict[str, Any]]:
    since = (datetime.now() - timedelta(hours=hours)).isoformat(timespec="seconds")
    with db() as c:
        rows = c.execute("SELECT ts,mean_conf,n_dets,inference_ms FROM ai_metrics_ts WHERE ts>=? ORDER BY ts ASC", (since,)).fetchall()
    return [{"ts": r["ts"], "mean_conf": None if r["mean_conf"] is None else round(float(r["mean_conf"]), 4), "n_dets": int(r["n_dets"] or 0), "inference_ms": None if r["inference_ms"] is None else round(float(r["inference_ms"]), 1)} for r in rows]


def confidence_trend(hours: float = 24.0) -> dict[str, Any]:
    s = [x for x in list_metrics_timeseries(hours) if x.get("mean_conf") is not None]
    if len(s) < 5:
        return {"direction": "flat", "delta_mean_conf": 0.0, "earlier": None, "later": None, "points": len(s), "message": "Collecting data — need more samples."}
    c = [float(x["mean_conf"]) for x in s]
    k = max(1, len(c) // 2)
    e = sum(c[:k]) / k
    l = sum(c[k:]) / max(1, len(c) - k)
    d = l - e
    return {"direction": "up" if d > 0.012 else ("down" if d < -0.012 else "flat"), "delta_mean_conf": round(d, 4), "earlier": round(e, 3), "later": round(l, 3), "points": len(c), "message": None}


def last_inference_sample() -> dict[str, Any]:
    with db() as c:
        r = c.execute("SELECT ts,mean_conf,n_dets,inference_ms FROM ai_metrics_ts ORDER BY ts DESC LIMIT 1").fetchone()
    if not r:
        return {}
    return {"ts": r["ts"], "mean_conf": None if r["mean_conf"] is None else round(float(r["mean_conf"]), 4), "n_dets": int(r["n_dets"] or 0), "inference_ms": None if r["inference_ms"] is None else round(float(r["inference_ms"]), 1)}
