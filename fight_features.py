"""Per-tick state features for fight prediction, from data/matches/<id>/players.parquet.

Snapshots sometimes omit players (about 40% of ticks miss at least one); a missing row is treated as not alive.
Teams are the two sides of the map at the first snapshot (opposite signs of y).
"""

import os

import numpy as np
import polars as pl

import fight_labels as fl

COLS = [
    "tick",
    "steam_id",
    "x",
    "y",
    "health",
    "max_health",
    "is_alive",
    "souls",
    "hero_id",
    "kills",
    "deaths",
    "hero_damage",
    "level",
    "gold_net_worth",
]
DEAD_DIST = 30000.0


def load_objectives(d: str) -> dict:
    return objectives_from_frames(
        pl.read_parquet(os.path.join(d, "objectives.parquet")), pl.read_parquet(os.path.join(d, "mid_boss.parquet"))
    )


def objectives_from_frames(o: pl.DataFrame, mid_boss: pl.DataFrame) -> dict:
    """Structures and Mid Boss as health-over-time series. Team a is the side whose patron has y > 0."""
    o = o.sort("entity_id", "tick")
    pat = o.filter(pl.col("objective_type") == "patron").unique(subset=["entity_id"])
    a_team = pat.filter(pl.col("y") > 0)["team_num"][0]
    structs, boss = [], []
    for g in o.partition_by("entity_id"):
        row = g.row(0, named=True)
        if row["objective_type"] == "mid_boss":
            boss.append(g)
            continue
        structs.append(
            {
                "type": row["objective_type"],
                "lane": int(row["lane"]),
                "is_a": row["team_num"] == a_team,
                "x": float(row["x"]),
                "y": float(row["y"]),
                "ticks": g["tick"].to_numpy(),
                "hp": g["health"].to_numpy(),
                "mhp": g["max_health"].to_numpy(),
            }
        )
    ev = mid_boss.filter(pl.col("event").is_in(["spawned", "killed"]))
    return {
        "a_team": int(a_team),
        "structs": structs,
        "boss_hp": pl.concat(boss).sort("tick") if boss else None,
        "boss_events": (ev["tick"].to_numpy(), (ev["event"] == "spawned").to_numpy()),
    }


def load_match(d: str) -> dict | None:
    """Return (n, 12) arrays per player slot, or None if the match isn't a clean 6v6."""
    p = pl.read_parquet(os.path.join(d, "players.parquet"), columns=COLS)
    obj = load_objectives(d)
    win = pl.read_parquet(os.path.join(d, "meta.parquet"))["winning_team_num"][0]
    return match_from_frames(p, obj, bool(win == obj["a_team"]))


def match_from_frames(p: pl.DataFrame, obj: dict, a_wins: bool) -> dict | None:
    p = p.select(COLS).sort("tick", "steam_id")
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
            *[
                pl.col(c).forward_fill().over("steam_id")
                for c in ("souls", "max_health", "kills", "deaths", "hero_damage", "level", "hero_id", "gold_net_worth")
            ]
        )
        .with_columns(
            pl.col("is_alive").fill_null(False),
            pl.col("health").fill_null(0),
            pl.col("x").fill_null(0.0),
            pl.col("y").fill_null(0.0),
            pl.col("souls").fill_null(0),
            pl.col("max_health").fill_null(1),
            *[pl.col(c).fill_null(0) for c in ("kills", "deaths", "hero_damage", "level", "hero_id", "gold_net_worth")],
        )
        .sort("tick", "steam_id")
    )
    n = p["tick"].n_unique()

    def a(col, dtype=np.float32):
        return p[col].to_numpy().reshape(n, 12).astype(dtype)

    return {
        "obj": obj,
        "a_wins": a_wins,
        "tick": p["tick"].unique(maintain_order=True).to_numpy(),
        "x": a("x"),
        "y": a("y"),
        "hp": (p["health"] / p["max_health"].clip(lower_bound=1)).to_numpy().reshape(n, 12).astype(np.float32),
        "alive": a("is_alive", bool),
        "souls": a("souls"),
        "kills": a("kills"),
        "deaths": a("deaths"),
        "dmg": a("hero_damage"),
        "level": a("level"),
        "nw": a("gold_net_worth"),
        "hero": a("hero_id", np.int32),
        "maxhp": a("max_health"),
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
    starts = eng["start_tick"].to_numpy()
    act, ax_, ay_ = fl.current_positions(eng, t)
    f["n_active"] = act.sum(1).astype(np.float32)
    if act.shape[1]:
        zone = (
            (np.nan_to_num(ax_)[:, :, None] - centers[None, None, :, 0]) ** 2
            + (np.nan_to_num(ay_)[:, :, None] - centers[None, None, :, 1]) ** 2
        ).argmin(2)
    else:
        zone = np.zeros(act.shape, dtype=int)
    for z in range(len(centers)):
        f[f"active_zone{z}"] = (act & (zone == z)).sum(1).astype(np.float32)
    last = np.searchsorted(starts, t, side="right") - 1
    since = (t - starts[np.maximum(last, 0)]) / fl.TICK_RATE if len(starts) else 0.0
    f["since_last_onset_s"] = np.where(last >= 0, since, 9999.0).astype(np.float32)

    # --- movement: where each team is heading, and whether they are closing on each other ---
    dt1, dt3 = 1, 3  # snapshots back (2 s and 6 s)

    def lag(a, k):
        return np.concatenate([np.repeat(a[:1], k, 0), a[:-k]])

    for k, tag in ((dt1, "2s"), (dt3, "6s")):
        for name in ("a", "b"):
            cx, cy = f[f"{name}_cx"], f[f"{name}_cy"]
            f[f"{name}_vx_{tag}"] = (cx - lag(cx, k)) / (2.0 * k)
            f[f"{name}_vy_{tag}"] = (cy - lag(cy, k)) / (2.0 * k)
        f[f"centroid_closing_{tag}"] = (lag(f["centroid_dist"], k) - f["centroid_dist"]) / (2.0 * k)
        f[f"cross_closing_{tag}"] = (lag(f["min_cross_dist"], k) - f["min_cross_dist"]) / (2.0 * k)
    x1, y1, al1 = lag(x, dt1), lag(y, dt1), lag(alive, dt1)
    vx, vy = (x - x1) / 2.0, (y - y1) / 2.0
    moving = alive & al1 & (np.hypot(vx, vy) > 150.0)
    speed = np.maximum(np.hypot(vx, vy), 1e-6)
    dzx = centers[None, None, :, 0] - x[:, :, None]
    dzy = centers[None, None, :, 1] - y[:, :, None]
    dz = np.maximum(np.hypot(dzx, dzy), 1e-6)
    toward = ((vx[:, :, None] * dzx + vy[:, :, None] * dzy) / (speed[:, :, None] * dz) > 0.7) & (dz < 7000)
    toward &= moving[:, :, None]
    for z in range(len(centers)):
        f[f"a_toward_zone{z}"] = (toward[:, :, z] & team).sum(1).astype(np.float32)
        f[f"b_toward_zone{z}"] = (toward[:, :, z] & ~team).sum(1).astype(np.float32)

    # --- objectives: what is alive, where, and where is being hit right now ---
    ob = m["obj"]
    K = len(centers)
    alive_zone = {True: np.zeros((n, K), np.float32), False: np.zeros((n, K), np.float32)}
    hit_zone = np.zeros((n, K), np.float32)
    n_alive = {(ty, a): np.zeros(n, np.float32) for ty in ("walker", "barracks", "shrine") for a in (True, False)}
    patron_hp = {True: np.ones(n, np.float32), False: np.ones(n, np.float32)}
    window = 6 * fl.TICK_RATE
    for st in ob["structs"]:
        idx = np.searchsorted(st["ticks"], t, side="right") - 1
        # Max health as of this tick, not over the whole match (it changes between patron phases, which gives away the winner).
        mhp_now = np.maximum(st["mhp"][np.maximum(idx, 0)], 1)
        hp_now = np.where(idx >= 0, st["hp"][np.maximum(idx, 0)], mhp_now)
        up = hp_now > 0
        zid = int(((st["x"] - centers[:, 0]) ** 2 + (st["y"] - centers[:, 1]) ** 2).argmin())
        if st["type"] == "patron":
            patron_hp[st["is_a"]] = (hp_now / mhp_now).astype(np.float32)
        else:
            alive_zone[st["is_a"]][:, zid] += up
            n_alive[(st["type"], st["is_a"])] += up
        dmg = st["ticks"][1:][np.diff(st["hp"]) < 0]
        hit_zone[:, zid] += (np.searchsorted(dmg, t, side="right") - np.searchsorted(dmg, t - window, side="right")) > 0
    for (ty, a), v in n_alive.items():
        f[f"{ty}_alive_{'a' if a else 'b'}"] = v
    f["patron_hp_a"], f["patron_hp_b"] = patron_hp[True], patron_hp[False]
    for z in range(K):
        f[f"struct_a_zone{z}"] = alive_zone[True][:, z]
        f[f"struct_b_zone{z}"] = alive_zone[False][:, z]
        f[f"struct_hit_zone{z}"] = hit_zone[:, z]

    ev_t, ev_spawn = ob["boss_events"]
    j = np.searchsorted(ev_t, t, side="right") - 1
    if len(ev_t):
        f["boss_alive"] = np.where(j >= 0, ev_spawn[np.maximum(j, 0)], True).astype(np.float32)
        since = (t - ev_t[np.maximum(j, 0)]) / fl.TICK_RATE
        f["boss_since_event_s"] = np.where(j >= 0, since, 9999.0).astype(np.float32)
    else:
        f["boss_alive"] = np.ones(n, np.float32)
        f["boss_since_event_s"] = np.full(n, 9999.0, np.float32)
    hit_boss = np.zeros(n, np.float32)
    if ob["boss_hp"] is not None:
        bt, bh = ob["boss_hp"]["tick"].to_numpy(), ob["boss_hp"]["health"].to_numpy()
        dmg = bt[1:][np.diff(bh) < 0]
        hit_boss = (
            (np.searchsorted(dmg, t, side="right") - np.searchsorted(dmg, t - window, side="right")) > 0
        ).astype(np.float32)
    f["boss_hit"] = hit_boss
    # Soul Urn and powerups appear on a 5-minute cycle (urn from 10:00), so where fights form depends on the phase.
    f["cycle_s"] = (f["game_s"] % 300).astype(np.float32)
    f["to_next_cycle_s"] = (300 - f["cycle_s"]).astype(np.float32)

    names = list(f)
    return np.column_stack([f[c] for c in names]).astype(np.float32), names


LANE_FLIP = {1: 6, 4: 4, 6: 1, 0: 0}


def rotate180(m: dict, eng):
    """The same match seen from the other side.

    The map is point-symmetric: rotating it 180 degrees about the origin swaps the two bases and lanes 1 and 6
    (lane 4 maps to itself). So negating every position, swapping the teams and the lane ids gives a valid match.
    """
    import polars as pl

    m2 = dict(m)
    m2["x"], m2["y"] = -m["x"], -m["y"]
    m2["team"] = ~m["team"]
    m2["a_wins"] = not m["a_wins"]
    if "extra" in m:  # facing direction turns with the map
        m2["extra"] = {**m["extra"], "yaw_sin": -m["extra"]["yaw_sin"], "yaw_cos": -m["extra"]["yaw_cos"]}
    obj = dict(m["obj"])
    obj["structs"] = [
        {**s, "x": -s["x"], "y": -s["y"], "is_a": not s["is_a"], "lane": LANE_FLIP.get(s["lane"], s["lane"])}
        for s in m["obj"]["structs"]
    ]
    m2["obj"] = obj
    e2 = eng.with_columns(
        (-pl.col("x")).alias("x"),
        (-pl.col("y")).alias("y"),
        pl.col("track_x").list.eval(-pl.element()).alias("track_x"),
        pl.col("track_y").list.eval(-pl.element()).alias("track_y"),
    )
    return m2, e2
