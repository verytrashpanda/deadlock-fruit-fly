"""Predict where fights will start: a probability per map zone, at every tick, fights in progress or not.

    python fight_heatmap.py data/matches --zones 12 --render renders/minimap.png --video renders/match.mp4

Zones are k-means clusters of engagement start positions from the training matches. One binary LightGBM model per
zone predicts "an engagement starts in this zone within the horizon". Zones are independent, so several fights can
be predicted (and be under way) at once. Features describe the current tick only, including which engagements are
already active. The split is by match.
"""

import argparse
import glob
import os
import subprocess

import lightgbm as lgb
import matplotlib
import numpy as np
import polars as pl
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.metrics import log_loss, roc_auc_score

import fight_features as ff
import fight_labels as fl
import fight_outcome as fout
import lake_objectives as lake_obj
import minimap_state as mstate_mod
import objective_model as omod
import player_model as pmod
import win_model as wmod

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("matches")
ap.add_argument("--zones", type=int, default=12)
ap.add_argument("--horizon", type=float, default=15.0)
ap.add_argument("--quiet", type=float, default=10.0)
ap.add_argument("--radius", type=float, default=3000.0)
ap.add_argument("--holdout", type=int, default=100)
ap.add_argument("--augment", action="store_true", help="add every training match rotated 180 degrees")
ap.add_argument("--max-train", type=int, default=0, help="use only this many training matches")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--render", default="", help="output .png: three held-out fights over the minimap")
ap.add_argument("--video", default="", help="output .mp4: one whole held-out match")
ap.add_argument("--minimap", default="assets/Map_colored.png")
args = ap.parse_args()
K = args.zones

data = {}
for d in sorted(glob.glob(os.path.join(args.matches, "*"))):
    if not os.path.exists(os.path.join(d, "meta.parquet")):
        continue
    m = ff.load_match(d)
    if m is None:
        continue
    data[int(os.path.basename(d))] = (m, fl.load_engagements(d, args.quiet, args.radius))
mids = np.array(sorted(data))
np.random.default_rng(args.seed).shuffle(mids)
test_ids, train_ids = mids[: args.holdout].tolist(), mids[args.holdout :].tolist()
if args.max_train:
    train_ids = train_ids[: args.max_train]
print(f"{len(mids)} matches ({len(train_ids)} train / {len(test_ids)} held out)")

if args.augment:
    for i in list(train_ids):
        data[-i] = ff.rotate180(*data[i])
        train_ids.append(-i)
    print(f"augmented: {len(train_ids)} training matches (originals plus 180-degree rotations)")
pts = np.concatenate([data[i][1][["x", "y"]].to_numpy() for i in train_ids])
centers = KMeans(K, n_init=5, random_state=args.seed).fit(pts).cluster_centers_


def build(ids):
    X, Y, A, T = [], [], [], []
    for i in ids:
        m, eng = data[i]
        feats, names = ff.derive(m, centers, eng)
        y, full = fl.onset_labels(m["tick"], eng, centers, args.horizon)
        X.append(feats[full])
        Y.append(y[full])
        A.append(feats[full][:, names.index("n_active")] > 0)
        T.append(np.column_stack([np.full(full.sum(), i), m["tick"][full]]))
    return np.concatenate(X), np.concatenate(Y), np.concatenate(A), np.concatenate(T), names


Xtr, Ytr, _, _, names = build(train_ids)
Xte, Yte, active_te, rows_te, _ = build(test_ids)
print(
    f"train rows {len(Xtr)}, test rows {len(Xte)} ({active_te.mean():.0%} with a fight in progress), features {len(names)}"
)

models = [
    lgb.LGBMClassifier(
        n_estimators=150,
        learning_rate=0.06,
        num_leaves=15,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        verbose=-1,
        random_state=args.seed,
    ).fit(Xtr, Ytr[:, k])
    for k in range(K)
]


def predict(X):
    return np.column_stack([mod.predict_proba(X)[:, 1] for mod in models])


P = predict(Xte)
prior = Ytr.mean(0)


def any_onset(p):
    return 1 - np.prod(1 - p, axis=1)


# Fight-soon, split by whether a fight is already under way.
y_any = Yte.any(1)
print("any fight starting within the horizon:")
for name, mask in (
    ("all ticks", np.ones(len(Yte), bool)),
    ("no fight in progress", ~active_te),
    ("fight in progress", active_te),
):
    print(
        f"  {name:21s} rows {mask.sum():6d}  onset rate {y_any[mask].mean():.3f}  AUC {roc_auc_score(y_any[mask], any_onset(P[mask])):.4f}"
    )

ll = np.mean([log_loss(Yte[:, k], P[:, k]) for k in range(K)])
ll_prior = np.mean([log_loss(Yte[:, k], np.full(len(Yte), prior[k])) for k in range(K)])
auc_z = np.mean([roc_auc_score(Yte[:, k], P[:, k]) for k in range(K) if 0 < Yte[:, k].sum() < len(Yte)])
print(f"per-zone log loss: model {ll:.4f}  prior {ll_prior:.4f}   mean per-zone AUC {auc_z:.4f}")

# Where, given that something starts: is a true zone among the top zones?
print(f"zone ranking on ticks where at least one fight starts ({K} zones):")
for name, mask in (("no fight in progress", ~active_te), ("fight in progress", active_te)):
    sel = y_any & mask
    rk = (-P[sel]).argsort(1)
    rk0 = np.tile((-prior).argsort(), (sel.sum(), 1))
    for tag, r in (("model", rk), ("prior", rk0)):
        top = [np.mean(np.take_along_axis(Yte[sel], r[:, :n], 1).any(1)) for n in (1, 3)]
        print(f"  {name:21s} {tag:5s} top-1 {top[0]:.3f}  top-3 {top[1]:.3f}")

# Which feature groups carry the signal (total split gain over all zone models).
gain = np.sum([mod.booster_.feature_importance("gain") for mod in models], axis=0)
groups: dict[str, float] = {}
for nme, gv in zip(names, gain):
    g = "zone occupancy" if "_zone" in nme and nme.split("_zone")[0] in ("a", "b") else None
    for pre, label in (
        ("a_toward", "heading to zone"),
        ("b_toward", "heading to zone"),
        ("active_zone", "fights under way"),
        ("struct_", "structures"),
        ("boss", "mid boss"),
        ("_closing", "closing speed"),
        ("cycle", "timers"),
        ("to_next", "timers"),
        ("since_last", "fights under way"),
        ("n_active", "fights under way"),
        ("_vx_", "team velocity"),
        ("_vy_", "team velocity"),
        ("_alive_", "structures"),
        ("patron", "structures"),
        ("_p", "per-player"),
    ):
        if g is None and (nme.startswith(pre) or pre in nme):
            g = label
            break
    groups[g or "team state"] = groups.get(g or "team state", 0.0) + gv
tot = sum(groups.values())
print(
    "feature groups by share of split gain:",
    ", ".join(f"{k} {v / tot:.0%}" for k, v in sorted(groups.items(), key=lambda kv: -kv[1])),
)

# --- rendering over the minimap ---------------------------------------------------------------------------------
# World -> minimap pixels is a linear fit to walker and patron positions (about 10 px residual on the art).
MM_AX, MM_BX, MM_AY, MM_BY = 0.023408, 249.50, -0.025093, 281.93


def to_px(x, y):
    return MM_AX * x + MM_BX, MM_AY * y + MM_BY


_cache = {}


def match_preds(mid):
    if mid not in _cache:
        m, eng = data[mid]
        _cache[mid] = predict(ff.derive(m, centers, eng)[0])
    return _cache[mid]


def zone_gaussians(shape, sigma=1800.0):
    h, w = shape
    px, py = np.meshgrid(np.arange(w), np.arange(h))
    wx, wy = (px - MM_BX) / MM_AX, (py - MM_BY) / MM_AY
    return np.stack(
        [np.exp(-((wx - centers[k, 0]) ** 2 + (wy - centers[k, 1]) ** 2) / (2 * sigma**2)) for k in range(K)]
    ).astype(np.float32)


_pos = {}


def active_positions(mid, ti):
    """(k, 2) world positions of the engagements under way at snapshot index ti."""
    if mid not in _pos:
        _pos[mid] = fl.current_positions(data[mid][1], data[mid][0]["tick"])
    act, x, y = _pos[mid]
    return np.column_stack([x[ti][act[ti]], y[ti][act[ti]]])


if args.render or args.video:
    mm = np.asarray(Image.open(args.minimap).convert("RGBA"))
    inside = mm[..., 3] > 0
    dim = mm.copy()
    dim[..., :3] = (dim[..., :3] * 0.55).astype(np.uint8)
    G = zone_gaussians(mm.shape[:2])

if args.render:
    os.makedirs(os.path.dirname(args.render) or ".", exist_ok=True)
    pick = []
    for mid in test_ids:
        eng = data[mid][1]
        for s in eng.filter(pl.col("start_tick") > 6000).sort("kills", descending=True).head(1).iter_rows(named=True):
            pick.append((mid, s))
        if len(pick) == 3:
            break
    frames = []
    for mid, s in pick:
        m, eng = data[mid]
        for lead in (15, 8, 2):
            ti = int(np.abs(m["tick"] - (s["start_tick"] - lead * fl.TICK_RATE)).argmin())
            p = match_preds(mid)[ti]
            frames.append((mid, s, lead, ti, p, np.tensordot(p, G, axes=1)))
    vmax = max(f[5].max() for f in frames)
    fig, axes = plt.subplots(len(pick), 3, figsize=(15, 5.6 * len(pick)), facecolor="#0b0e11")
    for ax, (mid, s, lead, ti, p, heat) in zip(axes.ravel(), frames):
        m, eng = data[mid]
        ax.imshow(dim)
        ax.imshow(
            np.ma.masked_where(~inside, heat),
            cmap="inferno",
            vmin=0,
            vmax=vmax,
            alpha=np.clip(heat / vmax, 0, 1) ** 0.9 * 0.7 * inside,
        )
        for mask, fc, ec in ((m["team"][ti], "white", "black"), (~m["team"][ti], "black", "white")):
            a = m["alive"][ti] & mask
            ax.scatter(*to_px(m["x"][ti][a], m["y"][ti][a]), s=85, c=fc, edgecolors=ec, linewidths=2, zorder=3)
        act = active_positions(mid, ti)
        if len(act):
            ax.scatter(
                *to_px(act[:, 0], act[:, 1]),
                s=1500,
                facecolors="none",
                edgecolors="#ff3b3b",
                linewidths=3,
                zorder=4,
            )
        ax.scatter(*to_px(s["x"], s["y"]), marker="*", s=520, c="#40ff7a", edgecolors="black", linewidths=1.5, zorder=5)
        ax.set_axis_off()
        ax.set_title(
            f"{lead}s before  |  P(any fight starts within 15s) = {any_onset(p[None])[0]:.2f}\nmatch {mid}",
            color="white",
            fontsize=12,
        )
    fig.suptitle(
        "Predicted fight starts (heat) | red ring = fight already under way | green star = the fight that follows",
        color="white",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(args.render, dpi=75, facecolor=fig.get_facecolor())
    print("wrote", args.render)

if args.video:
    mid = next(
        i for i in test_ids if 28 * 60 <= (data[i][0]["tick"][-1] - data[i][0]["tick"][0]) / fl.TICK_RATE <= 38 * 60
    )
    m, eng = data[mid]
    Pm = match_preds(mid)
    p_any = any_onset(Pm)
    ticks = m["tick"]
    t_s = ticks / fl.TICK_RATE
    h, w = mm.shape[:2]
    vmax = np.percentile(np.tensordot(Pm, G, axes=1).max((1, 2)), 95)

    # Who is winning each fight under way (trained on the same training matches).
    Xo, Xso, lo_, _, _, _ = fout.assemble(data, train_ids)
    om = fout.OutcomeModel(args.seed).fit(Xo, Xso, lo_)
    Xa, Xsa, _, ixa, _ = fout.build_rows(m, eng, decisive_only=False)
    win_a = np.full((len(ticks), len(eng)), np.nan)
    win_a[ixa[:, 0], ixa[:, 1]] = om.predict(Xa, Xsa)

    # Objectives: structures about to fall, Mid Boss, and what winning this fight is worth.
    def _stack(ids):
        parts = [omod.structure_rows(*data[i]) for i in ids]
        parts = [(p[0][::3], p[1][::3]) for p in parts if p is not None]
        return np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    Xs_tr, ys_tr = _stack(train_ids)
    struct_model = omod._lgb(args.seed).fit(Xs_tr, ys_tr)
    sres = omod.structure_rows(m, eng)
    sts_v, frac_v = omod.struct_state(m)
    spos = np.array([to_px(s["x"], s["y"]) for s in sts_v])
    owner_w = np.array([s["is_a"] for s in sts_v])
    p_fall = np.full((len(ticks), len(sts_v)), np.nan)
    if sres is not None:
        p_fall[sres[4][:, 0], sres[4][:, 1]] = struct_model.predict_proba(sres[0])[:, 1]
    bparts = [omod.boss_rows(data[i][0]) for i in train_ids]
    boss_model = omod._lgb(args.seed, leaves=7, mc=100).fit(
        np.vstack([b[0] for b in bparts]), np.concatenate([b[1] for b in bparts])
    )
    Xbv, _, _ = omod.boss_rows(m, horizon_ticks=0)
    ev_t_, ev_sp_ = m["obj"]["boss_events"]
    jb = np.searchsorted(ev_t_, ticks, side="right") - 1
    boss_up = np.where(jb >= 0, ev_sp_[np.maximum(jb, 0)], True)
    p_boss = np.full(len(ticks), np.nan)
    p_boss[boss_up] = boss_model.predict_proba(Xbv)[:, 1]
    crows = [omod.conversion_rows(*data[i]) for i in train_ids]
    crows = [c for c in crows if c is not None]
    conv_train = {
        k: (np.vstack([c[k] for c in crows]) if k in ("X", "Xs") else np.concatenate([c[k] for c in crows]))
        for k in ("X", "Xs", "a_wins", "conv_a", "conv_b")
    }
    conv_model = omod.ConversionModel(args.seed).fit(conv_train)
    cv = omod.conversion_rows(m, eng, decisive_only=False)
    conv_a = np.full((len(ticks), len(eng)), np.nan)
    conv_b = np.full((len(ticks), len(eng)), np.nan)

    prows = win_a[cv["idx"][:, 0], cv["idx"][:, 1]]
    pr_ = conv_model.predict(cv["X"], cv["Xs"], prows)
    conv_a[cv["idx"][:, 0], cv["idx"][:, 1]] = pr_["a_expected"]
    conv_b[cv["idx"][:, 0], cv["idx"][:, 1]] = pr_["b_expected"]

    # Win probability for the match (trained on the same training matches); the last few snapshots repeat the final value.
    Xw, Xsw, yw, _, _, _ = wmod.assemble(data, train_ids, stride=2)
    wmodel = wmod.WinModel(args.seed).fit(Xw, Xsw, yw)
    Xv, Xsv, _, _ = wmod.build_rows(m, eng)
    pw = wmodel.predict(Xv, Xsv)
    p_win = np.r_[pw, np.full(len(ticks) - len(pw), pw[-1])]

    # Per-player risk and who-to-watch from the player model (trained on the same training matches).
    pdata = {i: data[i] for i in train_ids + [mid]}
    Xp, lp, _, _, _ = pmod.assemble(pdata, train_ids, 10.0, stride=2)
    pm = pmod.PlayerModel(args.seed).fit(Xp, lp)
    Xm, _, _, ixm = pmod.build_rows(m, eng, 10.0)
    p_die, _, _, watch = pm.predict(Xm)
    risk = np.full((len(ticks), 12), np.nan)
    rank = np.full((len(ticks), 12), 99)
    risk[ixm[:, 0], ixm[:, 1]] = p_die
    for ti in np.unique(ixm[:, 0]):
        sel = ixm[:, 0] == ti
        order = (-watch[sel]).argsort()
        r = np.empty(sel.sum(), int)
        r[order] = np.arange(sel.sum())
        rank[ti, ixm[sel, 1]] = r

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#0b0e11")
    ax = fig.add_axes((0.02, 0.03, 0.46, 0.94))
    # Lane Guardians (Tier 1 Walkers) are not in the parsed replay data; their destroy times come from the lake.
    G_PX = {(True, 1): (87, 235), (True, 4): (250, 240), (True, 6): (441, 238),
            (False, 1): (60, 325), (False, 4): (250, 322), (False, 6): (415, 328)}  # fmt: skip
    g_keys = list(G_PX)
    g_px = np.array([G_PX[k] for k in g_keys], float)
    st0 = lake_obj.start_time_of(mid)
    t1 = lake_obj.tier1_times(mid, st0) if st0 is not None else {}
    g_when = np.array([t1[k] if t1.get(k) is not None else np.inf for k in g_keys], float)
    g_white = np.array([k[0] for k in g_keys])
    mstate = mstate_mod.MinimapState(mm, np.vstack([spos, g_px]))
    n_s = len(spos)
    bg_im = ax.imshow(dim)
    heat_im = ax.imshow(np.zeros((h, w)), cmap="inferno", vmin=0, vmax=vmax, alpha=np.zeros((h, w)))
    sc_a = ax.scatter([], [], s=95, c="white", edgecolors="black", linewidths=2, zorder=3)
    sc_b = ax.scatter([], [], s=95, c="black", edgecolors="white", linewidths=2, zorder=3)
    glow = ax.scatter([], [], s=900, c="#ff3b3b", alpha=0.35, linewidths=0, zorder=2)
    gold = ax.scatter([], [], s=420, facecolors="none", edgecolors="#ffd400", linewidths=3.5, zorder=4)
    gold_txt = [
        ax.text(0, 0, "", color="#ffd400", fontsize=12, weight="bold", zorder=6, ha="left", va="bottom")
        for _ in range(3)
    ]
    win_txt = [ax.text(0, 0, "", color="white", fontsize=12, weight="bold", zorder=7, ha="center", va="bottom",
                       bbox={"facecolor": "#ff3b3b", "alpha": 0.85, "pad": 2, "edgecolor": "none"}) for _ in range(3)]  # fmt: skip
    gone = ax.scatter([], [], s=330, marker="X", c="#ff2a2a", edgecolors="black", linewidths=1.5, zorder=3)
    hurt = ax.scatter([], [], s=360, facecolors="none", edgecolors="#ffd400", linewidths=3, zorder=3)
    left_txt = fig.text(0.76, 0.895, "", color="#cccccc", fontsize=13)
    warn = ax.scatter([], [], s=520, marker="D", facecolors="none", edgecolors="#ff8c1a", linewidths=3, zorder=4)
    warn_txt = [
        ax.text(0, 0, "", color="#ff8c1a", fontsize=10, weight="bold", zorder=6, ha="left", va="top") for _ in range(8)
    ]
    ring = ax.scatter([], [], s=2600, facecolors="none", edgecolors="#ff3b3b", linewidths=4, zorder=4)
    ax.set_axis_off()
    tl = fig.add_axes((0.54, 0.47, 0.44, 0.19), facecolor="#12171c")
    for e in eng.iter_rows(named=True):
        tl.axvspan(
            e["start_tick"] / fl.TICK_RATE / 60, e["end_tick"] / fl.TICK_RATE / 60, color="#ff3b3b", alpha=0.12, lw=0
        )
    tl.plot(t_s / 60, p_any, color="#ffb347", lw=1.6)
    cursor = tl.axvline(0, color="white", lw=1.5)
    tl.set_xlim(t_s[0] / 60, t_s[-1] / 60)
    tl.set_ylim(0, 1)
    tl.tick_params(colors="white")
    tl.set_title("P(a new fight starts within 15 s)   red = fights under way", color="white", fontsize=11)
    for sp in tl.spines.values():
        sp.set_color("#444")
    wn = fig.add_axes((0.54, 0.20, 0.44, 0.19), facecolor="#12171c")
    wn.axhline(0.5, color="#555", lw=1)
    wn.fill_between(t_s / 60, 0.5, p_win, where=p_win >= 0.5, color="#e8e8e8", alpha=0.35, lw=0)
    wn.fill_between(t_s / 60, 0.5, p_win, where=p_win < 0.5, color="#6b6b6b", alpha=0.55, lw=0)
    wn.plot(t_s / 60, p_win, color="#e8e8e8", lw=1.6)
    win_cursor = wn.axvline(0, color="white", lw=1.5)
    wn.set_xlim(t_s[0] / 60, t_s[-1] / 60)
    wn.set_ylim(0, 1)
    wn.tick_params(colors="white")
    wn.set_title("P(white team wins the game)", color="white", fontsize=11)
    for sp in wn.spines.values():
        sp.set_color("#444")
    win_now = fig.text(0.54, 0.715, "", color="#e8e8e8", fontsize=18)
    clock = fig.text(0.54, 0.88, "", color="white", fontsize=34, weight="bold")
    status = fig.text(0.54, 0.81, "", color="#ffb347", fontsize=18)
    live = fig.text(0.54, 0.76, "", color="#ff3b3b", fontsize=15)
    info = fig.text(0.54, 0.145, "", color="#cccccc", fontsize=14)
    fig.text(
        0.54,
        0.05,
        "white / black = the two teams   |   heat = where new fights will start\ngold 1-3 = who to watch   |   red glow = likely to die in 10 s\nfight label = who is ahead, and each team's chance of an objective\norange diamond = structure likely to fall in 60 s  |  icon gone = destroyed  |  ring = damaged",
        color="#888",
        fontsize=8.5,
    )

    os.makedirs(os.path.dirname(args.video) or ".", exist_ok=True)
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "1280x720", "-r", "12", "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", args.video],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    for i in range(len(ticks)):
        heat = np.tensordot(Pm[i], G, axes=1)
        heat_im.set_data(heat)
        heat_im.set_alpha(np.clip(heat / vmax, 0, 1) ** 0.9 * 0.7 * inside)
        a_ = m["alive"][i] & m["team"][i]
        b_ = m["alive"][i] & ~m["team"][i]
        sc_a.set_offsets(np.column_stack(to_px(m["x"][i][a_], m["y"][i][a_])))
        sc_b.set_offsets(np.column_stack(to_px(m["x"][i][b_], m["y"][i][b_])))
        px_, py_ = to_px(m["x"][i], m["y"][i])
        hot = alive_now = m["alive"][i]
        hot = alive_now & (risk[i] > 0.25)
        glow.set_offsets(np.column_stack([px_[hot], py_[hot]]) if hot.any() else np.empty((0, 2)))
        top3 = alive_now & (rank[i] < 3)
        gold.set_offsets(np.column_stack([px_[top3], py_[top3]]) if top3.any() else np.empty((0, 2)))
        for k, tx in enumerate(gold_txt):
            who = np.flatnonzero(alive_now & (rank[i] == k))
            if len(who):
                tx.set_position((px_[who[0]] + 9, py_[who[0]] - 9))
                tx.set_text(str(k + 1))
            else:
                tx.set_text("")
        act_i, ax_i, ay_i = _pos[mid] if mid in _pos else fl.current_positions(eng, ticks)
        live_e = np.flatnonzero(act_i[i])
        for k, tx in enumerate(win_txt):
            if k < len(live_e) and not np.isnan(win_a[i, live_e[k]]):
                pa = win_a[i, live_e[k]]
                tx.set_text(
                    f"{'white' if pa >= 0.5 else 'black'} ahead {max(pa, 1 - pa) * 100:.0f}%"
                    f"\nobjective: white {conv_a[i, live_e[k]] * 100:.0f}% / black {conv_b[i, live_e[k]] * 100:.0f}%"
                )
                wx, wy = to_px(ax_i[i, live_e[k]], ay_i[i, live_e[k]])
                tx.set_position((wx, wy - 42))
            else:
                tx.set_text("")
        fr = frac_v[i]
        dead = fr <= 0
        g_dead = t_s[i] >= g_when
        comp = mstate.render(np.concatenate([~dead, ~g_dead]))
        comp[..., :3] = (comp[..., :3] * 0.55).astype(np.uint8)
        bg_im.set_data(comp)
        lost = np.concatenate([dead, g_dead]) & ~mstate.matched  # icons that could not be cut out are marked instead
        all_px = np.vstack([spos, g_px])
        gone.set_offsets(all_px[lost] if lost.any() else np.empty((0, 2)))
        dmg_ = (fr > 0) & (fr < 0.995)
        hurt.set_offsets(spos[dmg_] if dmg_.any() else np.empty((0, 2)))
        hurt.set_edgecolors(plt.cm.RdYlGn(fr[dmg_]) if dmg_.any() else "none")
        left_txt.set_text(
            f"structures  W {int(((~dead) & owner_w).sum() + ((~g_dead) & g_white).sum())} | B {int(((~dead) & ~owner_w).sum() + ((~g_dead) & ~g_white).sum())}"
        )
        pf = p_fall[i]
        hot_s = np.flatnonzero(pf >= 0.10)
        pos_s = np.array([to_px(sts_v[j]["x"], sts_v[j]["y"]) for j in hot_s]).reshape(-1, 2)
        warn.set_offsets(pos_s if len(hot_s) else np.empty((0, 2)))
        for k, tx in enumerate(warn_txt):
            if k < len(hot_s):
                tx.set_position((pos_s[k, 0] + 10, pos_s[k, 1] - 6))
                tx.set_text(f"{pf[hot_s[k]] * 100:.0f}%")
            else:
                tx.set_text("")
        act = active_positions(mid, i)
        ring.set_offsets(np.column_stack(to_px(act[:, 0], act[:, 1])) if len(act) else np.empty((0, 2)))
        live.set_text(f"{len(act)} fight{'s' if len(act) != 1 else ''} under way" if len(act) else "")
        status.set_text(f"new fight within 15 s: {p_any[i] * 100:.0f}%")
        cursor.set_xdata([t_s[i] / 60] * 2)
        win_cursor.set_xdata([t_s[i] / 60] * 2)
        pw_i = p_win[i]
        win_now.set_text(f"{'white' if pw_i >= 0.5 else 'black'} to win: {max(pw_i, 1 - pw_i) * 100:.0f}%")
        clock.set_text(f"{int(t_s[i] // 60):02d}:{int(t_s[i] % 60):02d}")
        boss_s = (
            f"  |  Mid Boss dies <60s: {p_boss[i] * 100:.0f}%" if not np.isnan(p_boss[i]) and p_boss[i] >= 0.05 else ""
        )
        info.set_text(f"match {mid}   |   {int(a_.sum())} v {int(b_.sum())} alive{boss_s}")
        fig.canvas.draw()
        enc.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
    enc.stdin.close()
    enc.wait()
    print(f"wrote {args.video}: match {mid}, {len(ticks)} frames")
