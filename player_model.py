"""Per-player risk and involvement, and who to watch.

For every living player at every snapshot: probability of dying and of getting a kill in the next `horizon` seconds,
and the damage they will deal. "Who to watch" ranks players by expected involvement (damage plus kills and deaths).
Features describe the current tick only; the split is by match.

    python player_model.py data/matches
"""

import argparse
import glob
import os

import lightgbm as lgb
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import fight_features as ff
import fight_labels as fl

DEAD_DIST = 30000.0
KILL_VALUE = 2000.0  # one kill or death counts like this much damage when ranking involvement


def build_rows(m: dict, eng, horizon_s: float = 10.0):
    """Rows for living players with a full horizon. Returns (X, names, labels dict, index (tick_i, slot))."""
    tick = m["tick"]
    n = len(tick)
    x, y, hp, alive, team = m["x"], m["y"], m["hp"], m["alive"], m["team"]
    dist = np.hypot(x[:, :, None] - x[:, None, :], y[:, :, None] - y[:, None, :])
    same = team[:, :, None] == team[:, None, :]
    both = alive[:, :, None] & alive[:, None, :]
    enemy = both & ~same
    ally = both & same & ~np.eye(12, dtype=bool)[None]
    d_en = np.where(enemy, dist, np.inf)
    d_al = np.where(ally, dist, np.inf)

    def lag(a, k):
        return np.concatenate([np.repeat(a[:1], k, 0), a[:-k]])

    j = d_en.argmin(2)  # nearest enemy slot
    nd = np.where(np.isfinite(d_en.min(2)), d_en.min(2), DEAD_DIST)
    na = np.where(np.isfinite(d_al.min(2)), d_al.min(2), DEAD_DIST)
    r = np.arange(n)[:, None]
    vx, vy = (x - lag(x, 1)) / 2.0, (y - lag(y, 1)) / 2.0
    speed = np.hypot(vx, vy)
    ex, ey = x[r, j] - x, y[r, j] - y
    cos_en = (vx * ex + vy * ey) / (np.maximum(speed, 1e-6) * np.maximum(np.hypot(ex, ey), 1e-6))

    act, ax_, ay_ = fl.current_positions(eng, tick)
    if act.shape[1]:
        dfight = np.where(
            act[:, None, :], np.hypot(x[:, :, None] - ax_[:, None, :], y[:, :, None] - ay_[:, None, :]), np.inf
        ).min(2)
        dfight = np.where(np.isfinite(dfight), dfight, DEAD_DIST)
    else:
        dfight = np.full((n, 12), DEAD_DIST)

    allies_alive = (alive & team).sum(1)[:, None] * team + (alive & ~team).sum(1)[:, None] * ~team
    enemies_alive = (alive & ~team).sum(1)[:, None] * team + (alive & team).sum(1)[:, None] * ~team
    en3000 = (d_en < 3000).sum(2)
    al3000 = (d_al < 3000).sum(2)
    feats = {
        "team_a": team,
        "hp": hp,
        "maxhp": m["maxhp"],
        "hp_delta_2s": hp - lag(hp, 1),
        "level": m["level"],
        "souls_rel": m["souls"] - m["souls"].mean(1, keepdims=True),
        "hero": m["hero"],
        "nearest_enemy": nd,
        "nearest_ally": na,
        "enemies_1500": (d_en < 1500).sum(2),
        "enemies_3000": en3000,
        "allies_1500": (d_al < 1500).sum(2),
        "allies_3000": al3000,
        "balance_3000": al3000 + 1 - en3000,
        "allies_alive": allies_alive,
        "enemies_alive": enemies_alive,
        "speed": speed,
        "toward_enemy": cos_en,
        "dmg_dealt_2s": m["dmg"] - lag(m["dmg"], 1),
        "dmg_dealt_6s": m["dmg"] - lag(m["dmg"], 3),
        "kills": m["kills"],
        "deaths": m["deaths"],
        "game_s": np.repeat((tick / fl.TICK_RATE)[:, None], 12, 1),
        "n_active": np.repeat(act.sum(1)[:, None], 12, 1),
        "dist_fight": dfight,
    }
    names = list(feats)

    h = int(horizon_s * fl.TICK_RATE)
    fut = np.searchsorted(tick, tick + h, side="left")
    ok = (tick + h <= tick.max()) & (fut < n)
    fut = np.minimum(fut, n - 1)
    mask = alive & ok[:, None]
    labels = {
        "die": (m["deaths"][fut] > m["deaths"])[mask],
        "kill": (m["kills"][fut] > m["kills"])[mask],
        "dmg": (m["dmg"][fut] - m["dmg"])[mask].astype(np.float32),
    }
    labels["involve"] = (
        labels["dmg"] + KILL_VALUE * ((m["kills"][fut] - m["kills"])[mask] + (m["deaths"][fut] - m["deaths"])[mask])
    ).astype(np.float32)
    X = np.column_stack([np.asarray(feats[k], dtype=np.float32)[mask] for k in names])
    ti, slot = np.nonzero(mask)
    return X, names, labels, np.column_stack([ti, slot])


class PlayerModel:
    """Death and kill probabilities and expected damage; `watch_score` ranks players by expected involvement."""

    def __init__(self, seed: int = 0):
        kw = {
            "n_estimators": 250,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 200,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "verbose": -1,
            "random_state": seed,
        }
        self.die = lgb.LGBMClassifier(**kw)
        self.kill = lgb.LGBMClassifier(**kw)
        self.dmg = lgb.LGBMRegressor(**kw)

    def fit(self, X, labels):
        self.die.fit(X, labels["die"])
        self.kill.fit(X, labels["kill"])
        self.dmg.fit(X, np.log1p(np.maximum(labels["dmg"], 0)))
        return self

    def predict(self, X):
        p_die = self.die.predict_proba(X)[:, 1]
        p_kill = self.kill.predict_proba(X)[:, 1]
        e_dmg = np.expm1(self.dmg.predict(X))
        return p_die, p_kill, e_dmg, e_dmg + KILL_VALUE * (p_die + p_kill)


def assemble(data, ids, horizon_s=10.0, stride=1):
    """Stack rows over matches. `stride` keeps every n-th snapshot (consecutive snapshots are near-duplicates)."""
    Xs, ls, idx, mm = [], [], [], []
    for i in ids:
        X, names, lab, ix = build_rows(*data[i], horizon_s)
        keep = ix[:, 0] % stride == 0
        Xs.append(X[keep])
        ls.append({k: v[keep] for k, v in lab.items()})
        idx.append(ix[keep])
        mm.append(np.full(keep.sum(), i))
    labels = {k: np.concatenate([d[k] for d in ls]) for k in ls[0]}
    return np.concatenate(Xs), labels, np.concatenate(idx), np.concatenate(mm), names


def evaluate_watch(score, labels, index, mids, min_involve=1500.0):
    """Per (match, tick): is the most involved player among the top 1 / 3 by `score`?"""
    hits1 = hits3 = total = 0
    rnd1 = rnd3 = 0.0
    order = np.lexsort((index[:, 0], mids))
    mids, index, score, inv = mids[order], index[order], score[order], labels["involve"][order]
    keys = mids.astype(np.int64) * 100000 + index[:, 0]
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    ends = np.r_[starts[1:], len(keys)]
    for a, b in zip(starts, ends):
        if inv[a:b].max() < min_involve:
            continue
        k = b - a
        best = inv[a:b].argmax()
        rank = (-score[a:b]).argsort()
        hits1 += rank[0] == best
        hits3 += best in rank[:3]
        rnd1 += 1 / k
        rnd3 += min(3, k) / k
        total += 1
    return hits1 / total, hits3 / total, rnd1 / total, rnd3 / total, total


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("matches")
    ap.add_argument("--horizon", type=float, default=10.0)
    ap.add_argument("--holdout", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = {}
    for d in sorted(glob.glob(os.path.join(args.matches, "*"))):
        if not os.path.exists(os.path.join(d, "meta.parquet")):
            continue
        m = ff.load_match(d)
        if m is not None:
            data[int(os.path.basename(d))] = (m, fl.load_engagements(d))
    mids = np.array(sorted(data))
    np.random.default_rng(args.seed).shuffle(mids)  # same split as fight_heatmap.py
    test_ids, train_ids = mids[: args.holdout].tolist(), mids[args.holdout :].tolist()

    Xtr, ltr, _, _, names = assemble(data, train_ids, args.horizon, stride=2)
    Xte, lte, ixte, mte, _ = assemble(data, test_ids, args.horizon)
    print(
        f"{len(train_ids)} train / {len(test_ids)} held-out matches; rows {len(Xtr)} / {len(Xte)}; features {len(names)}"
    )
    print(
        f"base rates (held out): die {lte['die'].mean():.3f}  kill {lte['kill'].mean():.3f}  mean damage {lte['dmg'].mean():.0f}"
    )

    pm = PlayerModel(args.seed).fit(Xtr, ltr)
    p_die, p_kill, e_dmg, score = pm.predict(Xte)
    hp_i = names.index("hp")
    print(
        f"P(die in {args.horizon:.0f}s): AUC {roc_auc_score(lte['die'], p_die):.4f}  (low-health-only baseline {roc_auc_score(lte['die'], -Xte[:, hp_i]):.4f})"
    )
    print(f"P(kill in {args.horizon:.0f}s): AUC {roc_auc_score(lte['kill'], p_kill):.4f}")
    print(f"damage next {args.horizon:.0f}s: Spearman {spearmanr(e_dmg, lte['dmg']).statistic:.3f}")

    nd_i = names.index("nearest_enemy")
    base = {"expected involvement (model)": score, "closest to an enemy": -Xte[:, nd_i],
            "closest to a fight": -Xte[:, names.index("dist_fight")]}  # fmt: skip
    print("who-to-watch: most involved player in the next 10 s is in the top 1 / top 3 (random in brackets)")
    for k, v in base.items():
        h1, h3, r1, r3, tot = evaluate_watch(v, lte, ixte, mte)
        print(f"  {k:30s} top-1 {h1:.3f} ({r1:.3f})  top-3 {h3:.3f} ({r3:.3f})  [{tot} ticks]")
