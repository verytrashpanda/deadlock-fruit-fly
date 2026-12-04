"""Fight-onset labels on the player snapshot grid.

Detected teamfights overlap heavily (about 120 per match), so "a fight starts soon" is true for most ticks.
Instead: merge overlapping fights into engagements, keep only onsets that follow a quiet gap, and label each
snapshot tick with whether an onset occurs within the horizon and where.

    python fight_labels.py data/matches --out data/fight_labels.parquet
"""

import argparse
import glob
import os

import numpy as np
import polars as pl

TICK_RATE = 64


def merge_engagements(fights: pl.DataFrame, quiet_s: float) -> pl.DataFrame:
    """Merge fights whose intervals overlap or sit within quiet_s of each other. Returns one row per engagement."""
    f = fights.sort("start_tick")
    gap = int(quiet_s * TICK_RATE)
    rows, cur = [], None
    for r in f.iter_rows(named=True):
        if cur is not None and r["start_tick"] <= cur["end_tick"] + gap:
            cur["end_tick"] = max(cur["end_tick"], r["end_tick"])
            cur["kills"] += r["kills"]
            cur["hero_damage"] += r["hero_damage"]
            cur["num_participants"] = max(cur["num_participants"], r["num_participants"])
        else:
            if cur is not None:
                rows.append(cur)
            cur = {k: r[k] for k in ("start_tick", "end_tick", "kills", "hero_damage", "num_participants")}
            # Location of the engagement is where its first fight happened.
            cur["x"], cur["y"] = r["center_x"], r["center_y"]
    if cur is not None:
        rows.append(cur)
    return pl.DataFrame(rows, schema_overrides={"start_tick": pl.Int64, "end_tick": pl.Int64})


def label_match(
    match_dir: str, horizon_s: float = 15.0, quiet_s: float = 10.0, min_participants: int = 4
) -> pl.DataFrame:
    """One row per snapshot tick: does an engagement start in (tick, tick + horizon], and where."""
    fights = pl.read_parquet(os.path.join(match_dir, "teamfights.parquet")).filter(
        pl.col("num_participants") >= min_participants
    )
    ticks = pl.read_parquet(os.path.join(match_dir, "players.parquet"), columns=["tick"])["tick"].unique().sort()
    t = ticks.to_numpy().astype(np.int64)
    lo, hi = int(t.min()), int(t.max())
    eng = merge_engagements(fights, quiet_s).filter(pl.col("start_tick").is_between(lo, hi))
    starts = eng["start_tick"].to_numpy()
    h = int(horizon_s * TICK_RATE)

    idx = np.searchsorted(starts, t, side="right")  # first onset strictly after each tick
    has = idx < len(starts)
    nxt = np.where(has, starts[np.minimum(idx, max(len(starts) - 1, 0))] if len(starts) else 0, 0)
    within = has & (nxt - t <= h)
    ex = eng["x"].to_numpy() if len(starts) else np.zeros(0)
    ey = eng["y"].to_numpy() if len(starts) else np.zeros(0)
    safe = np.minimum(idx, max(len(starts) - 1, 0))
    # Ticks without a full horizon before the last snapshot are unlabelled, not negative.
    full = t + h <= hi
    # A tick inside an active engagement is not an onset candidate for "quiet then fight" prediction.
    in_fight = np.zeros(len(t), dtype=bool)
    for s, e in zip(eng["start_tick"].to_list(), eng["end_tick"].to_list()):
        in_fight |= (t >= s) & (t <= e)

    return pl.DataFrame(
        {
            "match_id": int(os.path.basename(match_dir)) if os.path.basename(match_dir).isdigit() else 0,
            "tick": t,
            "onset_within": within,
            "ticks_to_onset": np.where(has, nxt - t, -1),
            "onset_x": np.where(within, ex[safe] if len(starts) else 0.0, np.nan),
            "onset_y": np.where(within, ey[safe] if len(starts) else 0.0, np.nan),
            "in_engagement": in_fight,
            "full_horizon": full,
        }
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("matches")
    ap.add_argument("--out", default="data/fight_labels.parquet")
    ap.add_argument("--horizon", type=float, default=15.0)
    ap.add_argument("--quiet", type=float, default=10.0)
    a = ap.parse_args()
    parts = []
    for d in sorted(glob.glob(os.path.join(a.matches, "*"))):
        if os.path.exists(os.path.join(d, "teamfights.parquet")) and os.path.exists(os.path.join(d, "players.parquet")):
            parts.append(label_match(d, a.horizon, a.quiet))
    df = pl.concat(parts)
    df.write_parquet(a.out)
    el = df.filter(pl.col("full_horizon") & ~pl.col("in_engagement"))
    print(
        f"{len(parts)} matches, {len(df)} ticks; quiet ticks with full horizon: {len(el)}, onset rate {el['onset_within'].mean():.3f}"
    )
