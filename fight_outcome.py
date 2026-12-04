"""Who wins the fight? Predicts, during a fight, which team will lose fewer players from here to its end.

One row per (snapshot, engagement under way). Features describe the players near the fight right now: how many are
alive, health, souls, recent damage, reinforcements close by, deaths so far. The label looks forward: among the
players near the fight now, which team loses fewer from this tick to five seconds after the engagement ends.
Ties are dropped. Every row is also built with the teams swapped, so the model has no side preference.

    python fight_outcome.py data/matches
"""

import argparse
import glob
import os

import lightgbm as lgb
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

import fight_features as ff
import fight_labels as fl

LOCAL_R = 3500.0
NEAR_R = 6000.0
TAIL_TICKS = 5 * fl.TICK_RATE


def _lag(a, k):
    return np.concatenate([np.repeat(a[:1], k, 0), a[:-k]])


def build_rows(m: dict, eng, decisive_only: bool = True):
    """Returns (X, X_swapped, label (team a better), index (tick_i, engagement), names).

    By default only decisive rows (the teams lose different numbers of players) are kept.
    """
    tick = m["tick"]
    act, ex, ey = fl.current_positions(eng, tick)
    ti, ej = np.nonzero(act)
    if len(ti) == 0:
        return None
    px, py = ex[ti, ej], ey[ti, ej]
    x, y, hp, alive, team = m["x"][ti], m["y"][ti], m["hp"][ti], m["alive"][ti], m["team"][ti]
    d = np.hypot(x - px[:, None], y - py[:, None])
    local = alive & (d < LOCAL_R)
    near = alive & (d < NEAR_R)
    dmg6 = (m["dmg"] - _lag(m["dmg"], 3))[ti]
    dmg2 = (m["dmg"] - _lag(m["dmg"], 1))[ti]
    start_i = np.searchsorted(tick, eng["start_tick"].to_numpy()[ej], side="left").clip(0, len(tick) - 1)
    deaths_since = m["deaths"][ti] - m["deaths"][start_i]
    kills_since = m["kills"][ti] - m["kills"][start_i]
    since_start = (tick[ti] - eng["start_tick"].to_numpy()[ej]) / fl.TICK_RATE
    cx = np.hypot(x[:, :, None] - x[:, None, :], y[:, :, None] - y[:, None, :])
    cross = local[:, :, None] & local[:, None, :] & (team[:, :, None] != team[:, None, :])
    min_cross = np.where(cross, cx, np.inf).min((1, 2))
    min_cross = np.where(np.isfinite(min_cross), min_cross, 30000.0)

    def feats(mask_a):
        out = {}
        for tag, side in (("a", mask_a), ("b", ~mask_a)):
            lc = local & side
            out[f"{tag}_local"] = lc.sum(1)
            out[f"{tag}_near"] = (near & side).sum(1)
            out[f"{tag}_hp_sum"] = (hp * lc).sum(1)
            out[f"{tag}_hp_min"] = np.where(lc, hp, 9.0).min(1)
            out[f"{tag}_souls"] = (m["souls"][ti] * lc).sum(1)
            out[f"{tag}_level"] = (m["level"][ti] * lc).sum(1)
            out[f"{tag}_dmg6"] = (dmg6 * lc).sum(1)
            out[f"{tag}_dmg2"] = (dmg2 * lc).sum(1)
            out[f"{tag}_alive_all"] = (alive & side).sum(1)
            out[f"{tag}_deaths_since_start"] = (deaths_since * side).sum(1)
            out[f"{tag}_kills_since_start"] = (kills_since * side).sum(1)
        for k in ("local", "near", "hp_sum", "souls", "level", "dmg6", "dmg2", "alive_all"):
            out[f"diff_{k}"] = out[f"a_{k}"] - out[f"b_{k}"]
        out["since_start_s"] = since_start
        out["min_cross"] = min_cross
        out["game_s"] = tick[ti] / fl.TICK_RATE
        return out

    fa, fb = feats(team), feats(~team)
    names = list(fa)
    X = np.column_stack([fa[k] for k in names]).astype(np.float32)
    Xs = np.column_stack([fb[k] for k in names]).astype(np.float32)

    end_i = np.searchsorted(tick, eng["end_tick"].to_numpy()[ej] + TAIL_TICKS, side="right") - 1
    dd = m["deaths"][end_i] - m["deaths"][ti]
    lost_a = (dd * (local & team)).sum(1)
    lost_b = (dd * (local & ~team)).sum(1)
    keep = (lost_a != lost_b) if decisive_only else np.ones(len(ti), dtype=bool)
    label = (lost_b > lost_a)[keep]
    return X[keep], Xs[keep], label, np.column_stack([ti, ej])[keep], names


class OutcomeModel:
    def __init__(self, seed: int = 0):
        self.m = lgb.LGBMClassifier(
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=100,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            verbose=-1,
            random_state=seed,
        )

    def fit(self, X, Xs, label):
        self.m.fit(np.vstack([X, Xs]), np.concatenate([label, ~label]))
        return self

    def predict(self, X, Xs):
        """P(team a wins), symmetrised over the two team orderings."""
        return (self.m.predict_proba(X)[:, 1] + 1 - self.m.predict_proba(Xs)[:, 1]) / 2


def assemble(data, ids):
    parts = [build_rows(*data[i]) for i in ids]
    keep = [(i, p) for i, p in zip(ids, parts) if p is not None]
    X = np.vstack([p[0] for _, p in keep])
    Xs = np.vstack([p[1] for _, p in keep])
    lab = np.concatenate([p[2] for _, p in keep])
    idx = np.vstack([p[3] for _, p in keep])
    mid = np.concatenate([np.full(len(p[2]), i) for i, p in keep])
    return X, Xs, lab, idx, mid, keep[0][1][4]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("matches")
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
    np.random.default_rng(args.seed).shuffle(mids)  # same split as the other models
    test_ids, train_ids = mids[: args.holdout].tolist(), mids[args.holdout :].tolist()

    Xtr, Xstr, ltr, _, _, names = assemble(data, train_ids)
    Xte, Xste, lte, _, _, _ = assemble(data, test_ids)
    print(
        f"{len(train_ids)} train / {len(test_ids)} held-out matches; decisive rows {len(Xtr)} / {len(Xte)}; features {len(names)}"
    )
    print(f"team a better in {lte.mean():.3f} of held-out rows")

    model = OutcomeModel(args.seed).fit(Xtr, Xstr, ltr)
    p = model.predict(Xte, Xste)
    ix = {k: names.index(k) for k in ("diff_local", "diff_hp_sum", "since_start_s")}
    print(
        f"all rows: AUC {roc_auc_score(lte, p):.4f}  log loss {log_loss(lte, p):.4f}  accuracy {np.mean((p > 0.5) == lte):.3f}"
    )
    print(f"  baseline players near the fight (a - b): AUC {roc_auc_score(lte, Xte[:, ix['diff_local']]):.4f}")
    print(f"  baseline summed health (a - b):          AUC {roc_auc_score(lte, Xte[:, ix['diff_hp_sum']]):.4f}")
    print("by time since the engagement started:")
    t = Xte[:, ix["since_start_s"]]
    for lo, hi in ((0, 4), (4, 10), (10, 20), (20, 1e9)):
        sel = (t >= lo) & (t < hi)
        if sel.sum() > 200 and 0 < lte[sel].mean() < 1:
            print(
                f"  {lo:>2}-{min(hi, 99):>2}s  rows {sel.sum():6d}  AUC {roc_auc_score(lte[sel], p[sel]):.4f}"
                f"  accuracy {np.mean((p[sel] > 0.5) == lte[sel]):.3f}"
            )
    print("calibration (predicted P(team a better) bucket -> actual rate):")
    for lo in np.arange(0, 1, 0.2):
        sel = (p >= lo) & (p < lo + 0.2 + (lo > 0.7) * 1e-9)
        if sel.sum():
            print(
                f"  {lo:.1f}-{lo + 0.2:.1f}  rows {sel.sum():6d}  predicted {p[sel].mean():.3f}  actual {lte[sel].mean():.3f}"
            )
