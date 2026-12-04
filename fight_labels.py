"""Fight engagements and per-zone onset labels.

The teamfight detector reports about 120 overlapping fights per match. Fights that overlap or follow each other
within `quiet_s` *and* happen close together are merged into one engagement. Fights in different parts of the map
stay separate, so several engagements can be active at once.

    python fight_labels.py data/matches        # engagement counts per match
"""

import argparse
import glob
import math
import os

import numpy as np
import polars as pl

TICK_RATE = 64


def merge_engagements(fights: pl.DataFrame, quiet_s: float = 10.0, radius: float = 3000.0) -> pl.DataFrame:
    """One row per engagement: start/end tick, location of its first fight, kills, damage, participants, and the track
    of its fights (start tick and centre of each) so its position at any tick can be looked up.

    A fight joins an open engagement if it starts within `quiet_s` of that engagement's end and its centre is within
    `radius` of the engagement's latest centre; otherwise it starts a new engagement.
    """
    gap = int(quiet_s * TICK_RATE)
    open_: list[dict] = []
    done: list[dict] = []
    for r in fights.sort("start_tick").iter_rows(named=True):
        still = []
        for e in open_:
            (still if e["end_tick"] + gap >= r["start_tick"] else done).append(e)
        open_ = still
        best = None
        for e in open_:
            d = math.hypot(r["center_x"] - e["cx"], r["center_y"] - e["cy"])
            if d <= radius and (best is None or d < best[0]):
                best = (d, e)
        if best is not None:
            e = best[1]
            e["end_tick"] = max(e["end_tick"], r["end_tick"])
            e["kills"] += r["kills"]
            e["hero_damage"] += r["hero_damage"]
            e["num_participants"] = max(e["num_participants"], r["num_participants"])
            e["cx"], e["cy"] = r["center_x"], r["center_y"]
            e["track"].append((r["start_tick"], r["center_x"], r["center_y"]))
        else:
            open_.append(
                {
                    "start_tick": r["start_tick"],
                    "end_tick": r["end_tick"],
                    "kills": r["kills"],
                    "hero_damage": r["hero_damage"],
                    "num_participants": r["num_participants"],
                    "x": r["center_x"],
                    "y": r["center_y"],
                    "cx": r["center_x"],
                    "cy": r["center_y"],
                    "track": [(r["start_tick"], r["center_x"], r["center_y"])],
                }
            )
    rows = sorted(done + open_, key=lambda e: e["start_tick"])
    schema = {
        "start_tick": pl.Int64,
        "end_tick": pl.Int64,
        "kills": pl.Int64,
        "hero_damage": pl.Int64,
        "num_participants": pl.Int64,
        "x": pl.Float64,
        "y": pl.Float64,
    }
    out = pl.DataFrame([{k: v for k, v in e.items() if k not in ("cx", "cy", "track")} for e in rows], schema=schema)
    # Where the engagement is over time: the fights that make it up, in start order.
    return out.with_columns(
        pl.Series("track_start", [[t[0] for t in e["track"]] for e in rows], dtype=pl.List(pl.Int64)),
        pl.Series("track_x", [[t[1] for t in e["track"]] for e in rows], dtype=pl.List(pl.Float64)),
        pl.Series("track_y", [[t[2] for t in e["track"]] for e in rows], dtype=pl.List(pl.Float64)),
    )


def load_engagements(match_dir: str, quiet_s: float = 10.0, radius: float = 3000.0, min_participants: int = 4):
    fights = pl.read_parquet(os.path.join(match_dir, "teamfights.parquet")).filter(
        pl.col("num_participants") >= min_participants
    )
    return merge_engagements(fights, quiet_s, radius)


def current_positions(eng: pl.DataFrame, ticks: np.ndarray):
    """Per tick and engagement: is it under way, and where is it now (centre of its latest fight to have started).

    Returns (active (n, E) bool, x (n, E), y (n, E)); x and y are NaN where the engagement is not active.
    """
    n, E = len(ticks), len(eng)
    active = np.zeros((n, E), dtype=bool)
    x = np.full((n, E), np.nan)
    y = np.full((n, E), np.nan)
    for j, r in enumerate(eng.iter_rows(named=True)):
        ts = np.asarray(r["track_start"])
        idx = np.searchsorted(ts, ticks, side="right") - 1
        on = (ticks >= r["start_tick"]) & (ticks <= r["end_tick"]) & (idx >= 0)
        active[:, j] = on
        x[on, j] = np.asarray(r["track_x"])[idx[on]]
        y[on, j] = np.asarray(r["track_y"])[idx[on]]
    return active, x, y


def onset_labels(ticks: np.ndarray, eng: pl.DataFrame, centers: np.ndarray, horizon_s: float = 15.0):
    """Per tick and zone: does an engagement start in that zone in (tick, tick + horizon]?

    Returns (labels (n, K) bool, full_horizon (n,) bool). Ticks without a full horizon before the last snapshot are
    not labelled (full_horizon False) rather than counted as negative.
    """
    h = int(horizon_s * TICK_RATE)
    K = len(centers)
    y = np.zeros((len(ticks), K), dtype=bool)
    if len(eng):
        ex, ey = eng["x"].to_numpy(), eng["y"].to_numpy()
        zone = ((ex[:, None] - centers[None, :, 0]) ** 2 + (ey[:, None] - centers[None, :, 1]) ** 2).argmin(1)
        for s, z in zip(eng["start_tick"].to_numpy(), zone):
            y[(ticks >= s - h) & (ticks < s), z] = True
    return y, ticks + h <= ticks.max()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("matches")
    ap.add_argument("--quiet", type=float, default=10.0)
    ap.add_argument("--radius", type=float, default=3000.0)
    a = ap.parse_args()
    counts, concurrent = [], []
    for d in sorted(glob.glob(os.path.join(a.matches, "*"))):
        if not os.path.exists(os.path.join(d, "teamfights.parquet")):
            continue
        e = load_engagements(d, a.quiet, a.radius)
        counts.append(len(e))
        s, t = e["start_tick"].to_numpy(), e["end_tick"].to_numpy()
        grid = np.arange(s.min(), t.max(), 128) if len(e) else np.zeros(0)
        concurrent.append(((s[None, :] <= grid[:, None]) & (grid[:, None] <= t[None, :])).sum(1) if len(e) else grid)
    c = np.array(counts)
    allc = np.concatenate(concurrent)
    print(f"{len(c)} matches; engagements per match: min {c.min()} median {int(np.median(c))} max {c.max()}")
    print(
        f"active engagements per tick: 0: {np.mean(allc == 0):.2f}  1: {np.mean(allc == 1):.2f}  "
        f"2: {np.mean(allc == 2):.2f}  3+: {np.mean(allc >= 3):.2f}"
    )
