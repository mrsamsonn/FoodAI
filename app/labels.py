from __future__ import annotations

_UNKNOWN = {
    "unknown",
    "unknown item",
    "unknown (identify in review)",
}


def is_unknown_label(name: str) -> bool:
    n = (name or "").strip().lower()
    return (not n) or n in _UNKNOWN or n.startswith("unknown")
