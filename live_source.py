"""Row streams from the deadlock-api live broadcast query (Server-Sent Events)."""

import json
import threading
import time

import requests

BASE = "https://api.deadlock-api.com/v1"


def running_matches(min_age_s: float = 0.0, max_age_s: float = 1e9) -> list[tuple[int, str, float]]:
    """(match_id, broadcast_url, age in seconds) for running matches that have a broadcast URL, oldest first."""
    act = requests.get(f"{BASE}/matches/active", timeout=30).json()
    urls = {u["match_id"]: u["broadcast_url"] for u in requests.get(f"{BASE}/matches/live/urls", timeout=30).json()}
    now = time.time()
    out = [(a["match_id"], urls[a["match_id"]], now - a["start_time"]) for a in act if a["match_id"] in urls]
    return sorted((o for o in out if min_age_s <= o[2] <= max_age_s), key=lambda o: -o[2])


def stream(
    query: str, broadcast_url: str | None = None, match_id: int | None = None, stop: threading.Event | None = None
):
    """Yield row dicts as the broadcast is decoded. Raises on an `error` event."""
    params = {"query": query}
    if broadcast_url:
        params["broadcast_url"] = broadcast_url
    else:
        params["match_id"] = match_id
    with requests.get(f"{BASE}/matches/demo/live/query", params=params, stream=True, timeout=(10, 120)) as r:
        r.raise_for_status()
        event = None
        for line in r.iter_lines(decode_unicode=True):
            if stop is not None and stop.is_set():
                return
            if not line:
                continue
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:])
                if event == "error":
                    raise RuntimeError(data.get("error", data))
                if event == "end":
                    return
                if event in (None, "message", "row", "data") and "message" not in data:
                    yield data
                event = None if event in ("message", "row", "data") else event


def select(table: str, cols: list[str]) -> str:
    """SELECT with quoted column names (the query engine is case sensitive)."""
    return "SELECT " + ", ".join(f'"{c}"' for c in cols) + f" FROM {table}"
