"""Win probability from the replay state at every snapshot.

P(team a wins the match) from net worth, levels, kills, living players, structures, the Mid Boss and time. The label
is the match result, so rows from one match are strongly correlated: the split is by match, and the evaluation reports
by game time. Every row is also built with the teams swapped.

    python win_model.py data/matches
"""

import argparse
import glob
import os

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

import fight_features as ff
import fight_labels as fl

TICKS_DROPPED_AT_END = 5  # the last few snapshots straddle the end of the game


def build_rows(m: dict, eng):
    """Returns (X, X_swapped, names, game_s) for the snapshots of one match."""
    feats, names = ff.derive(m, np.zeros((1, 2)), eng)
    col = {k: feats[:, i] for i, k in enumerate(names)}
    team, alive = m["team"], m["alive"]
    n = len(m["tick"])

    def side(mask, tag, opp):
        out = {}
        for k, arr in (("nw", m["nw"]), ("level", m["level"]), ("kills", m["kills"]), ("deaths", m["deaths"])):
            out[k] = (arr * mask).sum(1)
        out["alive"] = (alive & mask).sum(1)
        out["hp"] = (m["hp"] * (alive & mask)).sum(1) / np.maximum((alive & mask).sum(1), 1)
        for ty in ("walker", "barracks", "shrine"):
            out[ty] = col[f"{ty}_alive_{tag}"]
        out["patron_hp"] = col[f"patron_hp_{tag}"]
        return out

    def feats_for(a_mask, a_tag, b_tag):
        a = side(a_mask, a_tag, b_tag)
        b = side(~a_mask, b_tag, a_tag)
        f = {f"a_{k}": v for k, v in a.items()} | {f"b_{k}": v for k, v in b.items()}
        for k in a:
            f[f"diff_{k}"] = a[k] - b[k]
        f["nw_share_a"] = a["nw"] / np.maximum(a["nw"] + b["nw"], 1)
        f["game_s"] = col["game_s"]
        f["boss_alive"] = col["boss_alive"]
        f["boss_since_s"] = col["boss_since_event_s"]
        return f

    fa = feats_for(team, "a", "b")
    fb = feats_for(~team, "b", "a")
    names = list(fa)
    X = np.column_stack([fa[k] for k in names]).astype(np.float32)
    Xs = np.column_stack([fb[k] for k in names]).astype(np.float32)
    keep = np.arange(n) < n - TICKS_DROPPED_AT_END
    return X[keep], Xs[keep], names, col["game_s"][keep]


class WinModel:
    def __init__(self, seed: int = 0):
        self.m = lgb.LGBMClassifier(
            n_estimators=150,
            learning_rate=0.03,
            num_leaves=4,
            min_child_samples=3000,
            subsample=0.7,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_lambda=50.0,
            verbose=-1,
            random_state=seed,
        )

    def fit(self, X, Xs, y):
        self.m.fit(np.vstack([X, Xs]), np.concatenate([y, ~y]))
        return self

    def predict(self, X, Xs):
        """P(team a wins), symmetrised over the two team orderings."""
        return (self.m.predict_proba(X)[:, 1] + 1 - self.m.predict_proba(Xs)[:, 1]) / 2


def assemble(data, ids, stride=1):
    Xs_, Xss_, ys_, gs_, ms_ = [], [], [], [], []
    for i in ids:
        m, eng = data[i]
        X, Xs, names, g = build_rows(m, eng)
        keep = np.arange(len(X)) % stride == 0
        Xs_.append(X[keep])
        Xss_.append(Xs[keep])
        ys_.append(np.full(keep.sum(), m["a_wins"]))
        gs_.append(g[keep])
        ms_.append(np.full(keep.sum(), i))
    return np.vstack(Xs_), np.vstack(Xss_), np.concatenate(ys_), np.concatenate(gs_), np.concatenate(ms_), names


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

    Xtr, Xstr, ytr, _, _, names = assemble(data, train_ids, stride=2)
    Xte, Xste, yte, gte, mte, _ = assemble(data, test_ids)
    print(
        f"{len(train_ids)} train / {len(test_ids)} held-out matches; rows {len(Xtr)} / {len(Xte)}; features {len(names)}"
    )
    print(f"team a won {np.mean([data[i][0]['a_wins'] for i in train_ids]):.3f} of training matches")

    model = WinModel(args.seed).fit(Xtr, Xstr, ytr)
    p = model.predict(Xte, Xste)
    nw_i = names.index("diff_nw")
    lr = LogisticRegression().fit(np.r_[Xtr[:, nw_i], -Xtr[:, nw_i]][:, None] / 1000, np.r_[ytr, ~ytr])
    p_nw = lr.predict_proba(Xte[:, nw_i][:, None] / 1000)[:, 1]
    print(
        f"all rows: AUC {roc_auc_score(yte, p):.4f}  log loss {log_loss(yte, p):.4f}  accuracy {np.mean((p > 0.5) == yte):.3f}"
    )
    print(f"  net-worth-only logistic: AUC {roc_auc_score(yte, p_nw):.4f}  log loss {log_loss(yte, p_nw):.4f}")
    print("by game time:  model AUC / log loss   net-worth-only AUC / log loss   accuracy")
    for lo, hi in ((0, 5), (5, 10), (10, 15), (15, 20), (20, 30), (30, 99)):
        sel = (gte >= lo * 60) & (gte < hi * 60)
        if sel.sum() > 500:
            print(
                f"  {lo:>2}-{hi:>2} min   {roc_auc_score(yte[sel], p[sel]):.3f} / {log_loss(yte[sel], p[sel]):.3f}"
                f"           {roc_auc_score(yte[sel], p_nw[sel]):.3f} / {log_loss(yte[sel], p_nw[sel]):.3f}"
                f"           {np.mean((p[sel] > 0.5) == yte[sel]):.3f}"
            )
    print("calibration (predicted bucket -> actual win rate):")
    for lo in np.arange(0, 1, 0.2):
        sel = (p >= lo) & (p < lo + 0.2 + (lo > 0.7) * 1e-9)
        if sel.sum():
            print(
                f"  {lo:.1f}-{lo + 0.2:.1f}  rows {sel.sum():6d}  predicted {p[sel].mean():.3f}  actual {yte[sel].mean():.3f}"
            )
    # Per match, so long matches don't dominate: the prediction at the halfway point.
    mid_rows = []
    for i in test_ids:
        sel = mte == i
        g = gte[sel]
        mid_rows.append((p[sel][np.abs(g - g.max() / 2).argmin()], data[i][0]["a_wins"]))
    pm, ym = np.array(mid_rows).T
    print(
        f"one prediction per match at its halfway point: AUC {roc_auc_score(ym, pm):.3f}  accuracy {np.mean((pm > 0.5) == ym):.3f}"
    )
