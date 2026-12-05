"""How far ahead does the heat map see, and is it more than "where people are close together"?

    python nn_analysis.py --model data/nn_models/heat_extra.pt

On the held-out matches, for snapshots where a fight starts within 15 s, compare the model's heat with simple
rules built from the same snapshot (player density, closest enemy pair, the usual place fights start), split by how
far ahead the fight is. Also asks how far past 15 s the fight-soon score still carries information.
"""

import argparse
import os

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import fight_features as ff
import fight_labels as fl
import nn_prototype as nnp
import nn_render as nr
import player_extra as pe

R = 2000.0
LEADS = [(0, 3), (3, 6), (6, 9), (9, 12), (12, 15)]


def grid_cells():
    xs = (np.arange(nnp.GRID) + 0.5) / nnp.GRID * 2 - 1
    gx, gy = np.meshgrid(xs, xs)
    return np.stack([gx.ravel(), gy.ravel()], -1) * nnp.EXTENT


def gaussian_heat(points, weights, cells, sigma):
    """(n, cells) normalised density from point sets: points (n, k, 2), weights (n, k)."""
    d2 = ((points[:, :, None, :] - cells[None, None]) ** 2).sum(-1)
    h = (weights[:, :, None] * np.exp(-d2 / (2 * sigma**2))).sum(1)
    return h / np.maximum(h.sum(1, keepdims=True), 1e-12)


def score(h, onset, cells):
    d = np.hypot(cells[None, :, 0] - onset[:, None, 0], cells[None, :, 1] - onset[:, None, 1])
    mass = (h * (d < R)).sum(1)
    peak = d[np.arange(len(h)), h.argmax(1)]
    return mass, peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--matches", default="data/matches")
    ap.add_argument(
        "--all-matches", action="store_true", help="use every parsed match in --matches, not the held-out ones"
    )
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net, ck = nr.load_model(args.model, dev)
    cells = grid_cells()

    rows = {"lead": [], "onset": [], "model": [], "density": [], "pair": [], "active": [], "pa": []}
    pa_all, next_all, prox_all = [], [], []
    if args.all_matches:
        ids = [
            int(x)
            for x in sorted(os.listdir(args.matches))
            if x.isdigit() and os.path.exists(os.path.join(args.matches, x, "meta.parquet"))
        ]
    else:
        ids = ck["test_ids"]
    for mid in ids:
        d = os.path.join(args.matches, str(mid))
        m = ff.load_match(d)
        if m is None:
            continue
        if ck["args"].get("extra"):
            m["extra"] = pe.load_extra(d, m)
        eng = fl.load_engagements(d)
        _, pa, ph, _ = nr.predict_match(net, ck, m, eng, dev)
        tick = m["tick"]
        starts = eng["start_tick"].to_numpy()
        ex, ey = eng["x"].to_numpy(), eng["y"].to_numpy()
        nxt = np.searchsorted(starts, tick, side="right")
        has = nxt < len(starts)
        nidx = np.minimum(nxt, max(len(starts) - 1, 0))
        lead_s = np.where(has, (starts[nidx] - tick) / fl.TICK_RATE, 1e9)
        full = tick + 30 * fl.TICK_RATE <= tick.max()
        act = fl.current_positions(eng, tick)[0].any(1)
        X, names = ff.derive(m, np.zeros((1, 2)), eng)
        prox = np.stack(
            [X[:, names.index(k)] for k in ("min_cross_dist", "n_cross_1500", "n_cross_3000", "centroid_dist")], 1
        )
        sel = np.flatnonzero(full)
        pa_all.append(pa[sel])
        next_all.append(lead_s[sel])
        prox_all.append(prox[sel])
        pos = sel[lead_s[sel] <= 15]
        if len(pos) == 0:
            continue
        onset = np.column_stack([ex[nidx[pos]], ey[nidx[pos]]])
        pts = np.stack([m["x"][pos], m["y"][pos]], -1)
        w = m["alive"][pos].astype(np.float64)
        dens = gaussian_heat(pts, w, cells, 2000.0)
        # closest living enemy pair midpoint
        a = m["alive"][pos]
        t_ = m["team"][pos]
        dist = np.hypot(pts[:, :, None, 0] - pts[:, None, :, 0], pts[:, :, None, 1] - pts[:, None, :, 1])
        ok = a[:, :, None] & a[:, None, :] & (t_[:, :, None] != t_[:, None, :])
        dist = np.where(ok, dist, np.inf).reshape(len(pos), -1)
        k = dist.argmin(1)
        i, j = k // 12, k % 12
        r = np.arange(len(pos))
        mid_pt = ((pts[r, i] + pts[r, j]) / 2)[:, None, :]
        pair = gaussian_heat(mid_pt, np.ones((len(pos), 1)), cells, 1500.0)
        rows["lead"].append(lead_s[pos])
        rows["onset"].append(onset)
        rows["model"].append(ph[pos])
        rows["density"].append(dens)
        rows["pair"].append(pair)
        rows["active"].append(act[pos])
        rows["pa"].append(pa[pos])
    R_ = {k: np.concatenate(v) for k, v in rows.items()}
    n = len(R_["lead"])
    # prior: where fights usually start (training fights are not loaded here; use the held-out start locations' average)
    d_ = np.hypot(cells[None, :, 0] - R_["onset"][:, None, 0], cells[None, :, 1] - R_["onset"][:, None, 1])
    prior = np.exp(-(d_**2) / (2 * 1500.0**2)).sum(0)
    prior = (prior / prior.sum())[None].repeat(n, 0)

    print(f"{n} held-out snapshots with a fight starting within 15 s\n")
    print("WHERE (probability within 2,000 units of the next fight's start | median distance of the peak):")
    print(
        f"{'lead':>9s} {'rows':>7s} | {'model':>13s} | {'player density':>15s} | {'closest pair':>13s} | {'usual spot':>13s}"
    )
    methods = {"model": R_["model"], "density": R_["density"], "pair": R_["pair"], "prior": prior}
    for lo, hi in LEADS + [(0, 15)]:
        sel = (R_["lead"] > lo) & (R_["lead"] <= hi)
        if sel.sum() < 100:
            continue
        out = []
        for H in methods.values():
            mass, peak = score(H[sel], R_["onset"][sel], cells)
            out.append(f"{mass.mean():5.2f} | {np.median(peak):6.0f}")
        print(f"{lo:>3d}-{hi:<3d} s {sel.sum():7d} | " + " | ".join(out))
    print("\n  ...restricted to snapshots with no fight already under way:")
    for lo, hi in LEADS + [(0, 15)]:
        sel = (R_["lead"] > lo) & (R_["lead"] <= hi) & ~R_["active"]
        if sel.sum() < 100:
            continue
        out = []
        for H in methods.values():
            mass, peak = score(H[sel], R_["onset"][sel], cells)
            out.append(f"{mass.mean():5.2f} | {np.median(peak):6.0f}")
        print(f"{lo:>3d}-{hi:<3d} s {sel.sum():7d} | " + " | ".join(out))

    pa_, nx_, prox_ = (np.concatenate(v) for v in (pa_all, next_all, prox_all))
    print("\nWHEN: how well the fight-soon score separates snapshots where a fight starts within L seconds")
    print(f"{'L':>5s} {'model':>7s} {'min enemy dist':>15s} {'proximity logistic':>19s}")
    # proximity-only logistic regression, fitted on half the held-out snapshots and scored on the other half
    half = np.arange(len(pa_)) % 2 == 0
    for L in (3, 6, 9, 15, 20, 30):
        y = nx_ <= L
        lr = LogisticRegression(max_iter=500).fit(np.log1p(prox_[half]), y[half])
        auc_lr = roc_auc_score(y[~half], lr.predict_proba(np.log1p(prox_[~half]))[:, 1])
        print(f"{L:>4d}s {roc_auc_score(y, pa_):7.3f} {roc_auc_score(y, -prox_[:, 0]):15.3f} {auc_lr:19.3f}")
    print("\nmean fight-soon score by true time until the next fight:")
    for lo, hi in [(0, 3), (3, 6), (6, 9), (9, 12), (12, 15), (15, 20), (20, 30), (30, 60)]:
        sel = (nx_ > lo) & (nx_ <= hi)
        print(f"  {lo:>2d}-{hi:<2d} s: {pa_[sel].mean():.2f}  ({sel.sum()} snapshots)")


if __name__ == "__main__":
    main()
