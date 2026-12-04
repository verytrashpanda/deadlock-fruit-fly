"""Fight events read directly from the player snapshots, instead of the replay parser's fight detector.

A player dealing hero damage between two snapshots is in combat. Combat players, plus the enemies close to them, are
grouped by distance into fights; each fight is a row in the same shape the parser's fight table uses, so
`fight_labels.merge_engagements` turns them into engagements (several can be under way at once, in different places).

    python combat_events.py data/matches        # compare with the parser's engagements
"""

import argparse
import glob
import os

import numpy as np
import polars as pl

import fight_features as ff
import fight_labels as fl

LINK = 2500.0  # players closer than this belong to the same fight
ENEMY_NEAR = 2500.0  # an enemy this close to a damage dealer is part of the fight
MIN_DAMAGE = 30  # hero damage in one interval that counts as combat (chip damage is ignored)
MIN_PLAYERS = 3


def snapshot_fights(m: dict) -> pl.DataFrame:
    tick, x, y, alive, team, dmg = m["tick"], m["x"], m["y"], m["alive"], m["team"], m["dmg"]
    dd = np.zeros_like(dmg)
    dd[1:] = dmg[1:] - dmg[:-1]
    rows = []
    for i in range(1, len(tick)):
        dealers = np.flatnonzero((dd[i] >= MIN_DAMAGE) & alive[i])
        if len(dealers) == 0:
            continue
        pos = np.column_stack([x[i], y[i]])
        part = set(dealers.tolist())
        for j in dealers:
            enemy = alive[i] & (team[i] != team[i, j]) & (np.hypot(*(pos - pos[j]).T) < ENEMY_NEAR)
            part |= set(np.flatnonzero(enemy).tolist())
        part = sorted(part)
        # Single-link clusters over the participants.
        left = set(part)
        while left:
            seed = left.pop()
            comp = {seed}
            frontier = [seed]
            while frontier:
                a = frontier.pop()
                near = [b for b in left if np.hypot(*(pos[a] - pos[b])) < LINK]
                for b in near:
                    left.discard(b)
                    comp.add(b)
                    frontier.append(b)
            members = sorted(comp)
            both = len({bool(team[i, k]) for k in members}) == 2
            if len(members) >= MIN_PLAYERS and both and any(k in dealers for k in members):
                c = pos[members].mean(0)
                rows.append(
                    {
                        "start_tick": int(tick[i - 1]),
                        "end_tick": int(tick[i]),
                        "center_x": float(c[0]),
                        "center_y": float(c[1]),
                        "num_participants": len(members),
                        "kills": 0,
                        "hero_damage": int(dd[i, [k for k in members if k in dealers]].sum()),
                    }
                )
    schema = {
        "start_tick": pl.Int64,
        "end_tick": pl.Int64,
        "center_x": pl.Float64,
        "center_y": pl.Float64,
        "num_participants": pl.Int64,
        "kills": pl.Int64,
        "hero_damage": pl.Int64,
    }
    return pl.DataFrame(rows, schema=schema)


def snapshot_engagements(m: dict, quiet_s: float = 10.0, radius: float = 3000.0) -> pl.DataFrame:
    return fl.merge_engagements(snapshot_fights(m), quiet_s, radius)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("matches")
    ap.add_argument("--limit", type=int, default=40)
    a = ap.parse_args()
    n_new, n_old, hit_new, hit_old, conc_new, conc_old = [], [], 0, 0, [], []
    tot_new = tot_old = 0
    for d in sorted(glob.glob(os.path.join(a.matches, "*")))[: a.limit]:
        m = ff.load_match(d)
        if m is None:
            continue
        new = snapshot_engagements(m)
        old = fl.load_engagements(d)
        n_new.append(len(new))
        n_old.append(len(old))
        ns, nx, ny = new["start_tick"].to_numpy(), new["x"].to_numpy(), new["y"].to_numpy()
        os_, ox, oy = old["start_tick"].to_numpy(), old["x"].to_numpy(), old["y"].to_numpy()

        def matched(sa, xa, ya, sb, xb, yb):
            ok = 0
            for s, x, y in zip(sa, xa, ya):
                near = (np.abs(sb - s) <= 10 * fl.TICK_RATE) & (np.hypot(xb - x, yb - y) <= 3000)
                ok += bool(near.any())
            return ok

        hit_new += matched(ns, nx, ny, os_, ox, oy)  # new onsets that the parser also has
        hit_old += matched(os_, ox, oy, ns, nx, ny)  # parser onsets that the new events also have
        tot_new += len(new)
        tot_old += len(old)
    print(f"engagements per match: snapshots median {int(np.median(n_new))}  parser median {int(np.median(n_old))}")
    print(f"snapshot onsets also in the parser's (within 10 s and 3000 units): {hit_new / tot_new:.2f}")
    print(f"parser onsets also in the snapshot events: {hit_old / tot_old:.2f}")
