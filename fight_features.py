"""Per-tick state features for fight prediction, from data/matches/<id>/players.parquet.

Snapshots sometimes omit players (about 40% of ticks miss at least one); a missing row is treated as not alive.
Teams are the two sides of the map at the first snapshot (opposite signs of y).
"""

import os

import numpy as np
import polars as pl

import fight_labels as fl

COLS = ["tick", "steam_id", "x", "y", "health", "max_health", "is_alive", "souls"]
DEAD_DIST = 30000.0


def load_match(d: str) -> dict | None:
    """Return (n, 12) arrays per player slot, or None if the match isn't a clean 6v6."""
    p = pl.read_parquet(os.path.join(d, "players.parquet"), columns=COLS).sort("tick", "steam_id")
    ids = p["steam_id"].unique()
    if len(ids) != 12:
        return None
    first = p.filter(pl.col("tick") == p["tick"].min()).select("steam_id", (pl.col("y") > 0).alias("team"))
    if len(first) != 12 or first["team"].sum() != 6:
        return None
    grid = p.select("tick").unique().join(ids.to_frame(), how="cross").join(first, on="steam_id")
    p = (
        grid.join(p, on=["tick", "steam_id"], how="left")
        .sort("steam_id", "tick")
        .with_columns(
            pl.col("souls").forward_fill().over("steam_id"), pl.col("max_health").forward_fill().over("steam_id")
        )
        .with_columns(
            pl.col("is_alive").fill_null(False),
            pl.col("health").fill_null(0),
            pl.col("x").fill_null(0.0),
            pl.col("y").fill_null(0.0),
            pl.col("souls").fill_null(0),
            pl.col("max_health").fill_null(1),
        )
        .sort("tick", "steam_id")
    )
    n = p["tick"].n_unique()

    def a(col, dtype=np.float32):
        return p[col].to_numpy().reshape(n, 12).astype(dtype)

    return {
        "tick": p["tick"].unique(maintain_order=True).to_numpy(),
        "x": a("x"),
        "y": a("y"),
        "hp": (p["health"] / p["max_health"].clip(lower_bound=1)).to_numpy().reshape(n, 12).astype(np.float32),
        "alive": a("is_alive", bool),
        "souls": a("souls"),
        "team": a("team", bool),
    }


def derive(m: dict, centers: np.ndarray, eng) -> tuple[np.ndarray, list[str]]:
    """Feature matrix for one match.

    `centers` (K, 2) are zone centres used for occupancy counts. `eng` is the match's engagement table; only what has
    already started by each tick is used (which fights are active, and time since the last one began).
    """
    x, y, hp, alive, souls, team = (m[k] for k in ("x", "y", "hp", "alive", "souls", "team"))
    n = len(x)
    f: dict[str, np.ndarray] = {"game_s": m["tick"] / fl.TICK_RATE}

    for name, mask in (("a", team), ("b", ~team)):
        w = (alive & mask).astype(np.float32)
        cnt = w.sum(1)
        safe = np.maximum(cnt, 1)
        cx, cy = (x * w).sum(1) / safe, (y * w).sum(1) / safe
        f[f"{name}_alive"] = cnt
        f[f"{name}_hp"] = (hp * w).sum(1) / safe
        f[f"{name}_souls"] = (souls * mask).sum(1)
        f[f"{name}_cx"], f[f"{name}_cy"] = cx, cy
        f[f"{name}_spread"] = np.sqrt((((x - cx[:, None]) ** 2 + (y - cy[:, None]) ** 2) * w).sum(1) / safe)
    f["souls_diff"] = f["a_souls"] - f["b_souls"]
    f["centroid_dist"] = np.hypot(f["a_cx"] - f["b_cx"], f["a_cy"] - f["b_cy"])

    dist = np.hypot(x[:, :, None] - x[:, None, :], y[:, :, None] - y[:, None, :])
    cross = team[:, :, None] & ~team[:, None, :] & alive[:, :, None] & alive[:, None, :]
    cross |= ~team[:, :, None] & team[:, None, :] & alive[:, :, None] & alive[:, None, :]
    dist = np.where(cross, dist, np.inf)
    flat = dist.reshape(n, -1)
    k = flat.argmin(1)
    mn = flat.min(1)
    f["min_cross_dist"] = np.where(np.isfinite(mn), mn, 20000.0)
    f["n_cross_1500"] = (dist < 1500).sum((1, 2)).astype(np.float32) / 2
    f["n_cross_3000"] = (dist < 3000).sum((1, 2)).astype(np.float32) / 2
    i, j = k // 12, k % 12
    r = np.arange(n)
    f["closest_x"], f["closest_y"] = (x[r, i] + x[r, j]) / 2, (y[r, i] + y[r, j]) / 2

    # Per player (sorted by distance to the nearest living enemy so slots are permutation-invariant).
    nd = np.where(np.isfinite(dist.min(2)), dist.min(2), DEAD_DIST)
    nd = np.where(alive, nd, DEAD_DIST)
    for name, mask in (("a", team[0]), ("b", ~team[0])):
        idx = np.flatnonzero(mask)
        order = np.argsort(nd[:, idx], axis=1)
        ndt = np.take_along_axis(nd[:, idx], order, 1)
        hpt = np.take_along_axis(np.where(alive, hp, 0)[:, idx], order, 1)
        for s in range(6):
            f[f"{name}_p{s}_nd"] = ndt[:, s]
            f[f"{name}_p{s}_hp"] = hpt[:, s]

    # Zone occupancy: living players per team nearest to each zone centre.
    d2 = (x[:, :, None] - centers[None, None, :, 0]) ** 2 + (y[:, :, None] - centers[None, None, :, 1]) ** 2
    zone = d2.argmin(2)
    for z in range(len(centers)):
        in_z = (zone == z) & alive
        f[f"a_zone{z}"] = (in_z & team).sum(1).astype(np.float32)
        f[f"b_zone{z}"] = (in_z & ~team).sum(1).astype(np.float32)

    # Fights already under way at each tick (known to anyone watching), never fights that have not started.
    t = m["tick"]
    starts, ends = eng["start_tick"].to_numpy(), eng["end_tick"].to_numpy()
    ez = (
        (
            (eng["x"].to_numpy()[:, None] - centers[None, :, 0]) ** 2
            + (eng["y"].to_numpy()[:, None] - centers[None, :, 1]) ** 2
        ).argmin(1)
        if len(eng)
        else np.zeros(0, dtype=int)
    )
    act = (starts[None, :] <= t[:, None]) & (t[:, None] <= ends[None, :])
    f["n_active"] = act.sum(1).astype(np.float32)
    for z in range(len(centers)):
        f[f"active_zone{z}"] = act[:, ez == z].sum(1).astype(np.float32)
    last = np.searchsorted(starts, t, side="right") - 1
    f["since_last_onset_s"] = np.where(last >= 0, (t - starts[np.maximum(last, 0)]) / fl.TICK_RATE, 9999.0).astype(
        np.float32
    )

    names = list(f)
    return np.column_stack([f[c] for c in names]).astype(np.float32), names
