"""Extra per-player signals from columns the first feature set ignored.

Respawn countdowns, time since combat, damage dealt and taken, ultimate cooldown timers, shop and regen flags,
facing direction, height, farming and item count. The player time fields run on the game clock, which is offset from
tick / 64 by a per-match amount (the pre-game wait, pauses), so the clock is estimated from death times: each death
gives the game clock at one snapshot, and a local median over nearby deaths gives the offset at every snapshot.
"""

import os

import numpy as np
import polars as pl

COLS = [
    "tick", "steam_id", "is_alive", "death_time", "respawn_time", "last_spawn_time", "in_combat_end_time",
    "in_combat_last_damage_time", "player_damage_dealt_last_damage_time", "player_damage_taken_last_damage_time",
    "in_item_shop", "in_regen_zone", "yaw", "z", "last_hits", "upgrade_ids", "has_ultimate_trained",
    "ultimate_cooldown_start", "ultimate_cooldown_end",
]  # fmt: skip
NAMES = [
    "respawn_left", "since_spawn", "since_combat", "since_dealt", "since_taken", "in_combat", "in_shop", "in_regen",
    "yaw_sin", "yaw_cos", "z", "last_hits_delta", "n_items", "ult_trained", "ult_start_rel", "ult_end_rel",
]  # fmt: skip
YAW = (NAMES.index("yaw_sin"), NAMES.index("yaw_cos"))


def clock_offset(t_s, deaths_t, deaths_clock, window=150.0):
    """Game clock minus tick/64 at every snapshot, from nearby deaths (robust to outliers and pauses)."""
    if len(deaths_t) < 3:
        return np.full(len(t_s), 60.0)
    order = np.argsort(deaths_t)
    dt, off = deaths_t[order], (deaths_clock - deaths_t)[order]
    out = np.empty(len(t_s))
    lo = np.searchsorted(dt, t_s - window)
    hi = np.searchsorted(dt, t_s + window)
    for i in range(len(t_s)):
        seg = off[lo[i] : hi[i]]
        if len(seg) < 3:
            k = np.argsort(np.abs(dt - t_s[i]))[:5]
            seg = off[k]
        out[i] = np.median(seg)
    return out


def load_extra(d: str, m: dict) -> dict:
    """(n, 12) float32 arrays aligned with the match's snapshot grid and player slots."""
    return extra_from_frame(pl.read_parquet(os.path.join(d, "players.parquet"), columns=COLS))


def extra_from_frame(p: pl.DataFrame) -> dict:
    p = p.select(COLS).with_columns(pl.col("upgrade_ids").list.len().alias("n_items"))
    ids = p["steam_id"].unique().sort()
    grid = p.select("tick").unique().join(ids.to_frame(), how="cross")
    cols = [c for c in COLS if c not in ("tick", "steam_id", "upgrade_ids")] + ["n_items"]
    p = (
        grid.join(p.drop("upgrade_ids"), on=["tick", "steam_id"], how="left")
        .sort("steam_id", "tick")
        .with_columns([pl.col(c).forward_fill().over("steam_id") for c in cols])
        .sort("tick", "steam_id")
    )
    n = p["tick"].n_unique()

    def a(c, fill=0.0):
        return p[c].fill_null(fill).to_numpy().reshape(n, 12).astype(np.float32)

    t_s = (p["tick"].unique(maintain_order=True).to_numpy() / 64.0).astype(np.float64)
    alive_raw = p["is_alive"].fill_null(False).to_numpy().reshape(n, 12)
    death = a("death_time")
    # Each first-dead snapshot pins the game clock: clock = death_time at about that snapshot.
    first_dead = alive_raw[1:] < alive_raw[:-1]
    idx_i, idx_s = np.nonzero(first_dead)
    dt_t = t_s[idx_i + 1]
    dt_clock = death[idx_i + 1, idx_s].astype(np.float64)
    good = dt_clock > 0
    clock = (t_s + clock_offset(t_s, dt_t[good], dt_clock[good]))[:, None]

    def rel(c, scale, lo, hi):
        return np.clip((a(c) - clock) / scale, lo, hi)

    ult_trained = a("has_ultimate_trained")
    lh = a("last_hits")
    lh_prev = np.concatenate([lh[:1], lh[:-1]])
    yaw = np.deg2rad(a("yaw"))
    out = {
        "respawn_left": np.where(alive_raw, 0.0, np.clip((a("respawn_time") - clock) / 60.0, 0, 2)),
        "since_spawn": np.clip((clock - a("last_spawn_time")) / 60.0, 0, 3),
        "since_combat": np.clip((clock - a("in_combat_last_damage_time")) / 30.0, 0, 3),
        "since_dealt": np.clip((clock - a("player_damage_dealt_last_damage_time")) / 30.0, 0, 3),
        "since_taken": np.clip((clock - a("player_damage_taken_last_damage_time")) / 30.0, 0, 3),
        "in_combat": (a("in_combat_end_time") > clock).astype(np.float32),
        "in_shop": a("in_item_shop"),
        "in_regen": a("in_regen_zone"),
        "yaw_sin": np.sin(yaw),
        "yaw_cos": np.cos(yaw),
        "z": a("z") / 1000.0,
        "last_hits_delta": np.clip((lh - lh_prev) / 5.0, 0, 3),
        "n_items": a("n_items") / 20.0,
        "ult_trained": ult_trained,
        "ult_start_rel": rel("ultimate_cooldown_start", 60.0, -3, 3) * ult_trained,
        "ult_end_rel": rel("ultimate_cooldown_end", 60.0, -3, 3) * ult_trained,
    }
    return {k: v.astype(np.float32) for k, v in out.items()}
