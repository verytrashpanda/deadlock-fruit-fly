"""Predict fight onsets from team-state features; match-disjoint split.

    python fight_model.py data/matches --seed 0

Features use only the current snapshot tick. Rows are quiet ticks (not inside an engagement) with a full horizon.
"""

import argparse
import glob
import os

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import log_loss, roc_auc_score

import fight_labels as fl

ap = argparse.ArgumentParser()
ap.add_argument("matches")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--horizon", type=float, default=15.0)
ap.add_argument("--quiet", type=float, default=10.0)
ap.add_argument("--holdout", type=int, default=100)
args = ap.parse_args()

COLS = ["tick", "steam_id", "x", "y", "health", "max_health", "is_alive", "souls", "in_combat_end_time", "level"]


def match_features(d: str) -> pl.DataFrame | None:
    p = pl.read_parquet(os.path.join(d, "players.parquet"), columns=COLS).sort("tick", "steam_id")
    # Some snapshots omit players (about 40% of ticks miss at least one); treat a missing row as not alive.
    ids = p["steam_id"].unique()
    if len(ids) != 12:
        return None
    first = p.filter(pl.col("tick") == p["tick"].min()).select("steam_id", (pl.col("y") > 0).alias("team"))
    if len(first) != 12:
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
    ticks = p["tick"].unique(maintain_order=True).to_numpy()
    x = p["x"].to_numpy().reshape(n, 12).astype(np.float32)
    y = p["y"].to_numpy().reshape(n, 12).astype(np.float32)
    hp = (p["health"] / p["max_health"].clip(lower_bound=1)).to_numpy().reshape(n, 12).astype(np.float32)
    alive = p["is_alive"].to_numpy().reshape(n, 12).astype(bool)
    souls = p["souls"].to_numpy().reshape(n, 12).astype(np.float32)
    team = p["team"].to_numpy().reshape(n, 12).astype(bool)
    game_s = ticks / fl.TICK_RATE

    out = {"tick": ticks, "game_s": game_s}
    cen = {}
    for name, m in (("a", team), ("b", ~team)):
        w = (alive & m).astype(np.float32)
        cnt = w.sum(1)
        safe = np.maximum(cnt, 1)
        cx, cy = (x * w).sum(1) / safe, (y * w).sum(1) / safe
        out[f"{name}_alive"] = cnt
        out[f"{name}_hp"] = (hp * w).sum(1) / safe
        out[f"{name}_souls"] = (souls * m).sum(1)
        out[f"{name}_spread"] = np.sqrt((((x - cx[:, None]) ** 2 + (y - cy[:, None]) ** 2) * w).sum(1) / safe)
        cen[name] = (cx, cy)
    out["souls_diff"] = out["a_souls"] - out["b_souls"]
    out["centroid_dist"] = np.hypot(cen["a"][0] - cen["b"][0], cen["a"][1] - cen["b"][1])

    # Cross-team pairwise distances among living players.
    dist = np.hypot(x[:, :, None] - x[:, None, :], y[:, :, None] - y[:, None, :])
    cross = team[:, :, None] & ~team[:, None, :] & alive[:, :, None] & alive[:, None, :]
    dist = np.where(cross, dist, np.inf)
    flat = dist.reshape(n, -1)
    k = flat.argmin(1)
    out["min_cross_dist"] = np.where(np.isfinite(flat.min(1)), flat.min(1), 20000.0)
    out["n_cross_1500"] = (dist < 1500).sum((1, 2)).astype(np.float32)
    out["n_cross_3000"] = (dist < 3000).sum((1, 2)).astype(np.float32)
    i, j = k // 12, k % 12
    r = np.arange(n)
    out["closest_x"] = (x[r, i] + x[r, j]) / 2
    out["closest_y"] = (y[r, i] + y[r, j]) / 2
    return pl.DataFrame(out)


rows = []
for d in sorted(glob.glob(os.path.join(args.matches, "*"))):
    if not os.path.exists(os.path.join(d, "meta.parquet")):
        continue
    f = match_features(d)
    if f is None:
        continue
    lab = fl.label_match(d, args.horizon, args.quiet).filter(pl.col("full_horizon") & ~pl.col("in_engagement"))
    mid = int(os.path.basename(d))
    rows.append(f.join(lab.drop("match_id"), on="tick").with_columns(pl.lit(mid).alias("match_id")))
df = pl.concat(rows)
print(f"{df['match_id'].n_unique()} matches, {len(df)} quiet ticks, onset rate {df['onset_within'].mean():.3f}")

mids = np.array(sorted(df["match_id"].unique().to_list()))
rng = np.random.default_rng(args.seed)
rng.shuffle(mids)
hold = set(mids[: args.holdout].tolist())
train_ids = [m for m in mids if m not in hold]
test = df.filter(pl.col("match_id").is_in(list(hold)))

feat_all = [
    c
    for c in df.columns
    if c
    not in {"match_id", "tick", "onset_within", "ticks_to_onset", "onset_x", "onset_y", "in_engagement", "full_horizon"}
]
feat_time = ["game_s"]
yt = test["onset_within"].to_numpy()
print(f"base-rate log loss {log_loss(yt, np.full(len(yt), yt.mean())):.4f}")
for name, feats in (("time only", feat_time), ("team state", feat_all)):
    for n_tr in (100, 250, len(train_ids)):
        tr = df.filter(pl.col("match_id").is_in(train_ids[:n_tr]))
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, verbose=-1, random_state=args.seed)
        m.fit(tr.select(feats).to_numpy(), tr["onset_within"].to_numpy())
        pr = m.predict_proba(test.select(feats).to_numpy())[:, 1]
        print(f"{name:11s} train={n_tr:3d}  AUC {roc_auc_score(yt, pr):.4f}  logloss {log_loss(yt, pr):.4f}")

# Location: how far is each guess from the true onset centre, on ticks that precede an onset.
pos = test.filter(pl.col("onset_within"))
tx, ty = pos["onset_x"].to_numpy(), pos["onset_y"].to_numpy()
tr_pos = df.filter(pl.col("match_id").is_in(train_ids) & pl.col("onset_within"))
mx, my = tr_pos["onset_x"].median(), tr_pos["onset_y"].median()
guesses = {
    "map median": (np.full(len(pos), mx), np.full(len(pos), my)),
    "closest enemy-ally pair midpoint": (pos["closest_x"].to_numpy(), pos["closest_y"].to_numpy()),
}
for name, (gx, gy) in guesses.items():
    e = np.hypot(gx - tx, gy - ty)
    print(f"location {name:34s} median err {np.median(e):7.0f}  p75 {np.percentile(e, 75):7.0f}")
