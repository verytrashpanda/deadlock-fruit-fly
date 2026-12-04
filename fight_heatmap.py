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
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.cluster import KMeans
from sklearn.metrics import log_loss, roc_auc_score

import fight_features as ff
import fight_labels as fl

ap = argparse.ArgumentParser()
ap.add_argument("matches")
ap.add_argument("--zones", type=int, default=12)
ap.add_argument("--horizon", type=float, default=15.0)
ap.add_argument("--quiet", type=float, default=10.0)
ap.add_argument("--holdout", type=int, default=100)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--render", default="renders/heatmap.png")
ap.add_argument("--minimap", default="assets/Map_colored.png")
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

# Render over the minimap: heat for each held-out engagement at 15 s, 8 s and 2 s before it starts.
# World -> minimap pixels is a linear fit to walker and patron positions (about 10 px residual on the art).
MM_AX, MM_BX, MM_AY, MM_BY = 0.023408, 249.50, -0.025093, 281.93


def to_px(x, y):
    return MM_AX * x + MM_BX, MM_AY * y + MM_BY


def heat_image(p, shape, sigma=1800.0):
    """Smooth heat: each zone contributes a Gaussian blob weighted by its probability."""
    h, w = shape
    px, py = np.meshgrid(np.arange(w), np.arange(h))
    wx, wy = (px - MM_BX) / MM_AX, (py - MM_BY) / MM_AY
    out = np.zeros(shape, dtype=np.float32)
    for k in range(K):
        out += p[k] * np.exp(-((wx - centers[k, 0]) ** 2 + (wy - centers[k, 1]) ** 2) / (2 * sigma**2))
    return out


if args.render:
    from PIL import Image

    mm = np.asarray(Image.open(args.minimap).convert("RGBA"))
    os.makedirs(os.path.dirname(args.render) or ".", exist_ok=True)
    inside = mm[..., 3] > 0
    pick = []
    for mid in test_ids:
        m, lab, eng = data[mid]
        for s in eng.filter(pl.col("start_tick") > 6000).sort("kills", descending=True).head(1).iter_rows(named=True):
            pick.append((mid, s))
        if len(pick) == 3:
            break
    row_of = {(int(a), int(b)): i for i, (a, b) in enumerate(rows_te)}
    fig, axes = plt.subplots(len(pick), 3, figsize=(15, 5.6 * len(pick)), facecolor="#0b0e11")
    vmax = None
    frames = []
    for mid, s in pick:
        m, lab, _ = data[mid]
        for lead in (15, 8, 2):
            ti = int(np.abs(m["tick"] - (s["start_tick"] - lead * fl.TICK_RATE)).argmin())
            key = (mid, int(m["tick"][ti]))
            p = (
                P[row_of[key], :K]
                if key in row_of
                else model.predict_proba(ff.derive(m, centers)[0][ti : ti + 1])[0, :K]
            )
            frames.append((mid, s, lead, ti, p, heat_image(p, mm.shape[:2])))
    vmax = max(f[5].max() for f in frames)
    for ax, (mid, s, lead, ti, p, heat) in zip(axes.ravel(), frames):
        m = data[mid][0]
        base = np.zeros_like(mm)
        base[...] = mm
        base[..., :3] = (base[..., :3] * 0.55).astype(np.uint8)  # dim the art so the heat reads
        ax.imshow(base)
        alpha = np.clip(heat / vmax, 0, 1) ** 0.8 * 0.85 * inside
        ax.imshow(np.ma.masked_where(~inside, heat), cmap="inferno", vmin=0, vmax=vmax, alpha=alpha)
        for mask, fc, ec in ((m["team"][ti], "white", "black"), (~m["team"][ti], "black", "white")):
            a = m["alive"][ti] & mask
            ax.scatter(*to_px(m["x"][ti][a], m["y"][ti][a]), s=85, c=fc, edgecolors=ec, linewidths=2, zorder=3)
        ax.scatter(*to_px(s["x"], s["y"]), marker="*", s=520, c="#40ff7a", edgecolors="black", linewidths=1.5, zorder=4)
        ax.set_axis_off()
        ax.set_title(f"{lead}s before  |  P(fight within 15s) = {p.sum():.2f}\nmatch {mid}", color="white", fontsize=12)
    fig.suptitle(
        "Predicted fight start (heat) | white / black = the two teams' living players | green star = where it began",
        color="white",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(args.render, dpi=75, facecolor=fig.get_facecolor())
    print("wrote", args.render)
