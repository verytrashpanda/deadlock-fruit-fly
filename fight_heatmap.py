"""Predict where the next fight will start: a heatmap over map zones, plus renders.

    python fight_heatmap.py data/matches --zones 12 --render renders/heatmap.png

Zones are k-means clusters of engagement start positions from the training matches. The model is a multiclass
LightGBM over (zone 0..K-1, none): the probability that the next engagement starts in each zone within the horizon.
Rows are quiet ticks (not inside an engagement) with a full horizon; the split is by match.
"""

import argparse
import glob
import os

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import log_loss, roc_auc_score  # noqa: E402

import fight_features as ff  # noqa: E402
import fight_labels as fl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("matches")
ap.add_argument("--zones", type=int, default=12)
ap.add_argument("--horizon", type=float, default=15.0)
ap.add_argument("--quiet", type=float, default=10.0)
ap.add_argument("--holdout", type=int, default=100)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--render", default="renders/heatmap.png")
args = ap.parse_args()
K = args.zones

# Load every match once.
data = {}
for d in sorted(glob.glob(os.path.join(args.matches, "*"))):
    if not os.path.exists(os.path.join(d, "meta.parquet")):
        continue
    m = ff.load_match(d)
    if m is None:
        continue
    lab = fl.label_match(d, args.horizon, args.quiet)
    assert np.array_equal(lab["tick"].to_numpy(), m["tick"]), d
    eng = fl.merge_engagements(
        pl.read_parquet(os.path.join(d, "teamfights.parquet")).filter(pl.col("num_participants") >= 4), args.quiet
    )
    data[int(os.path.basename(d))] = (m, lab, eng)
mids = np.array(sorted(data))
rng = np.random.default_rng(args.seed)
rng.shuffle(mids)
test_ids, train_ids = mids[: args.holdout].tolist(), mids[args.holdout :].tolist()
print(f"{len(mids)} matches ({len(train_ids)} train / {len(test_ids)} held out)")

# Zones from training engagements only.
pts = np.concatenate([data[i][2][["x", "y"]].to_numpy() for i in train_ids])
centers = KMeans(K, n_init=5, random_state=args.seed).fit(pts).cluster_centers_


def build(ids):
    X, y, keep_rows = [], [], []
    for i in ids:
        m, lab, _ = data[i]
        feats, names = ff.derive(m, centers)
        sel = (lab["full_horizon"] & ~lab["in_engagement"]).to_numpy()
        ox, oy = lab["onset_x"].to_numpy()[sel], lab["onset_y"].to_numpy()[sel]
        on = lab["onset_within"].to_numpy()[sel]
        z = np.where(
            on, ((ox[:, None] - centers[None, :, 0]) ** 2 + (oy[:, None] - centers[None, :, 1]) ** 2).argmin(1), K
        )
        X.append(feats[sel])
        y.append(z)
        keep_rows.append(np.column_stack([np.full(sel.sum(), i), m["tick"][sel]]))
    return np.concatenate(X), np.concatenate(y), np.concatenate(keep_rows), names


Xtr, ytr, _, names = build(train_ids)
Xte, yte, rows_te, _ = build(test_ids)
print(f"train rows {len(Xtr)}, test rows {len(Xte)}, onset rate {np.mean(yte < K):.3f}, features {len(names)}")

model = lgb.LGBMClassifier(
    objective="multiclass",
    n_estimators=150,
    learning_rate=0.06,
    num_leaves=15,
    min_child_samples=100,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.7,
    verbose=-1,
    random_state=args.seed,
)
model.fit(Xtr, ytr)
P = model.predict_proba(Xte)

prior = np.bincount(ytr, minlength=K + 1) / len(ytr)
print(
    f"multiclass log loss: model {log_loss(yte, P, labels=range(K + 1)):.4f}  prior {log_loss(yte, np.tile(prior, (len(yte), 1)), labels=range(K + 1)):.4f}"
)
print(f"onset AUC (1 - P(none)): {roc_auc_score(yte < K, 1 - P[:, K]):.4f}")

# Where, given that a fight is coming: rank zones.
on = yte < K
Pz = P[on, :K] / P[on, :K].sum(1, keepdims=True)
rank = (-Pz).argsort(1)
yz = yte[on]
pz_prior = prior[:K] / prior[:K].sum()
rank_prior = np.tile((-pz_prior).argsort(), (on.sum(), 1))
print(f"zone accuracy given an onset ({on.sum()} rows, {K} zones):")
for name, rk in (("model", rank), ("prior", rank_prior)):
    print(f"  {name:6s} top-1 {np.mean(rk[:, 0] == yz):.3f}  top-3 {np.mean((rk[:, :3] == yz[:, None]).any(1)):.3f}")
print(
    f"  mean probability on the true zone: model {Pz[np.arange(len(yz)), yz].mean():.3f}  prior {pz_prior[yz].mean():.3f}"
)

# Render: for held-out engagements show the heatmap at 15 s, 8 s and 2 s before the fight starts.
if args.render:
    os.makedirs(os.path.dirname(args.render) or ".", exist_ok=True)
    lo = np.array([-10000, -10000])
    hi = np.array([10000, 10000])
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 300), np.linspace(lo[1], hi[1], 300))
    cell_zone = ((gx[..., None] - centers[:, 0]) ** 2 + (gy[..., None] - centers[:, 1]) ** 2).argmin(-1)
    vmax = np.percentile(P[:, :K], 99.5)
    pick = []
    for mid in test_ids:
        m, lab, eng = data[mid]
        for s in eng.filter(pl.col("start_tick") > 6000).sort("kills", descending=True).head(1).iter_rows(named=True):
            pick.append((mid, s))
        if len(pick) == 3:
            break
    fig, axes = plt.subplots(len(pick), 3, figsize=(15, 5 * len(pick)), facecolor="#101418")
    row_of = {(int(a), int(b)): i for i, (a, b) in enumerate(rows_te)}
    for r_i, (mid, s) in enumerate(pick):
        m, lab, _ = data[mid]
        for c_i, lead in enumerate((15, 8, 2)):
            ax = axes[r_i, c_i]
            tgt = s["start_tick"] - lead * fl.TICK_RATE
            ti = int(np.abs(m["tick"] - tgt).argmin())
            key = (mid, int(m["tick"][ti]))
            if key in row_of:
                p = P[row_of[key], :K]
            else:  # tick is inside an earlier engagement or lacks a horizon: predict anyway for display
                p = model.predict_proba(ff.derive(m, centers)[0][ti : ti + 1])[0, :K]
            ax.imshow(
                p[cell_zone],
                extent=(lo[0], hi[0], lo[1], hi[1]),
                origin="lower",
                cmap="inferno",
                vmin=0,
                vmax=vmax,
                alpha=0.85,
            )
            for t, col in ((m["team"][ti], "#4da3ff"), (~m["team"][ti], "#ffb347")):
                a = m["alive"][ti] & t
                ax.scatter(m["x"][ti][a], m["y"][ti][a], s=90, c=col, edgecolors="white", linewidths=1.2, zorder=3)
            ax.scatter([s["x"]], [s["y"]], marker="*", s=420, c="#40ff7a", edgecolors="black", zorder=4)
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(lo[1], hi[1])
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"match {mid}: {lead}s before fight   P(any)={p.sum():.2f}", color="white", fontsize=11)
    fig.suptitle(
        "Predicted fight start location (heat), living players (blue/orange), actual start (green star)", color="white"
    )
    fig.tight_layout()
    fig.savefig(args.render, dpi=70, facecolor=fig.get_facecolor())
    print("wrote", args.render)
