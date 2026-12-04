"""Draw the transformer's heat map over the minimap for held-out fights.

    python nn_render.py --model data/nn_models/heat_w002.pt --matches data/matches

Writes `renders/nn_heat.png` (three fights at 15 s, 8 s and 2 s before they start) and `renders/nn_vs_zones.png`
(the heat head next to the same network's zone head drawn as blobs, 8 s before).
"""

import argparse
import os

import matplotlib
import numpy as np
import polars as pl
import torch
from PIL import Image
from scipy.ndimage import map_coordinates

import combat_events as ce
import fight_features as ff
import fight_labels as fl
import nn_prototype as nnp
import player_extra as pe

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# World -> minimap pixels: linear fit to walker and patron positions (about 10 px residual on the art).
MM_AX, MM_BX, MM_AY, MM_BY = 0.023408, 249.50, -0.025093, 281.93


def to_px(x, y):
    return MM_AX * x + MM_BX, MM_AY * y + MM_BY


def load_model(path, dev):
    ck = torch.load(path, weights_only=False, map_location=dev)
    a = ck["args"]
    nnp.K_WIN, nnp.FOURIER = a["window"], a["fourier"]
    nnp.EXTRA_DROP = set(filter(None, a.get("extra_drop", "").split(",")))
    net = nnp.Net(ck["fp"], ck["gd"], ck["n_hero"], ck["centers"], d=a["d"], layers=a["layers"], heat=True,
                  detach_heat=a.get("heat_detach", False)).to(dev)  # fmt: skip
    net.load_state_dict(ck["state"])
    net.eval()
    return net, ck


def predict_match(net, ck, m, eng, dev):
    D, _ = nnp.prep_match(m, eng, ck["centers"])
    D = nnp.stack([D])
    n = len(D["full"])
    pz, pa, ph = np.zeros((n, len(ck["centers"]))), np.zeros(n), np.zeros((n, nnp.GRID * nnp.GRID), np.float32)
    pd = np.zeros((n, 12), np.float32)
    with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
        for g, P, hero, G in nnp.batches(D, np.arange(n), 512, dev, ck["gmean"], ck["gstd"], ck["hero_map"]):
            z, dd, al, hl = net(P, hero, G)
            pd[g] = torch.sigmoid(dd.float()).cpu().numpy()
            pz[g] = torch.sigmoid(z.float()).cpu().numpy()
            pa[g] = torch.sigmoid(al.float()).cpu().numpy()
            ph[g] = torch.softmax(hl.float(), -1).cpu().numpy()
    return pz, pa, ph, pd


def make_video(net, ck, args, dev, mm, dim, inside, gi):
    import subprocess

    import lake_objectives as lake_obj
    import minimap_state as mstate_mod
    import objective_model as omod

    for mid in ck["test_ids"]:
        d = os.path.join(args.matches, str(mid))
        m = ff.load_match(d)
        if m is not None and ck["args"].get("extra"):
            m["extra"] = pe.load_extra(d, m)
        if m is not None and 28 * 60 <= (m["tick"][-1] - m["tick"][0]) / fl.TICK_RATE <= 38 * 60:
            break
    eng = ce.snapshot_engagements(m) if ck["args"]["events"] == "snapshots" else fl.load_engagements(d)
    _, pa, ph, pd = predict_match(net, ck, m, eng, dev)
    ticks = m["tick"]
    t_s = ticks / fl.TICK_RATE
    act, ax_, ay_ = fl.current_positions(eng, ticks)
    starts = eng["start_tick"].to_numpy()
    sx, sy = eng["x"].to_numpy(), eng["y"].to_numpy()
    vmax = np.percentile(ph.max(1) * pa, 97)

    # Minimap that follows the structures; lane Guardians come from the lake (the replay parser lacks them).
    sts, frac = omod.struct_state(m)
    spos = np.array([to_px(s["x"], s["y"]) for s in sts])
    g_px = {(True, 1): (87, 235), (True, 4): (250, 240), (True, 6): (441, 238),
            (False, 1): (60, 325), (False, 4): (250, 322), (False, 6): (415, 328)}  # fmt: skip
    g_keys = list(g_px)
    st0 = lake_obj.start_time_of(mid)
    t1 = lake_obj.tier1_times(mid, st0) if st0 is not None else {}
    g_when = np.array([t1[k] if t1.get(k) is not None else np.inf for k in g_keys], float)
    gp = np.array([g_px[k] for k in g_keys], float)
    mstate = mstate_mod.MinimapState(mm, np.vstack([spos, gp]))

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#0b0e11")
    ax = fig.add_axes((0.02, 0.03, 0.46, 0.94))
    bg = ax.imshow(dim)
    heat_im = ax.imshow(np.zeros(mm.shape[:2]), cmap="inferno", vmin=0, vmax=vmax, alpha=np.zeros(mm.shape[:2]))
    glow = ax.scatter([], [], s=900, c="#ff3b3b", alpha=0.35, linewidths=0, zorder=2)
    sc_a = ax.scatter([], [], s=95, c="white", edgecolors="black", linewidths=2, zorder=3)
    sc_b = ax.scatter([], [], s=95, c="black", edgecolors="white", linewidths=2, zorder=3)
    ring = ax.scatter([], [], s=2600, facecolors="none", edgecolors="#ff3b3b", linewidths=4, zorder=4)
    star = ax.scatter([], [], marker="*", s=560, c="#40ff7a", edgecolors="black", linewidths=1.5, zorder=5)
    ax.set_axis_off()
    tl = fig.add_axes((0.54, 0.42, 0.44, 0.25), facecolor="#12171c")
    for a, b in zip(starts, eng["end_tick"].to_numpy()):
        tl.axvspan(a / fl.TICK_RATE / 60, b / fl.TICK_RATE / 60, color="#ff3b3b", alpha=0.12, lw=0)
    tl.plot(t_s / 60, pa, color="#ffb347", lw=1.6)
    cursor = tl.axvline(0, color="white", lw=1.5)
    tl.set_xlim(t_s[0] / 60, t_s[-1] / 60)
    tl.set_ylim(0, 1)
    tl.tick_params(colors="white")
    tl.set_title("P(a fight starts within 15 s)   red = fights under way", color="white", fontsize=11)
    for sp in tl.spines.values():
        sp.set_color("#444")
    clock = fig.text(0.54, 0.86, "", color="white", fontsize=34, weight="bold")
    status = fig.text(0.54, 0.79, "", color="#ffb347", fontsize=18)
    live = fig.text(0.54, 0.73, "", color="#ff3b3b", fontsize=15)
    info = fig.text(0.54, 0.35, "", color="#cccccc", fontsize=13)
    fig.text(0.54, 0.05, "heat = where the next fight is predicted to start (brighter = more likely)\n"
             "red ring = fight under way  |  green star = a fight just started\nred glow = likely to die within 10 s\n"
             "white / black = the two teams  |  structure icons disappear when destroyed",
             color="#888", fontsize=9)  # fmt: skip

    os.makedirs(os.path.dirname(args.video) or ".", exist_ok=True)
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "1280x720", "-r", "12",
         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", args.video],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    for i in range(len(ticks)):
        h = map_coordinates(ph[i].reshape(nnp.GRID, nnp.GRID) * pa[i], gi, order=1, cval=0.0).astype(np.float32)
        heat_im.set_data(h)
        heat_im.set_alpha(np.clip(h / vmax, 0, 1) ** 0.7 * 0.9 * inside)
        dead = frac[i] <= 0
        g_dead = t_s[i] >= g_when
        comp = mstate.render(np.concatenate([~dead, ~g_dead]))
        comp[..., :3] = (comp[..., :3] * 0.55).astype(np.uint8)
        bg.set_data(comp)
        for sc, mask in ((sc_a, m["team"][i]), (sc_b, ~m["team"][i])):
            a = m["alive"][i] & mask
            sc.set_offsets(np.column_stack(to_px(m["x"][i][a], m["y"][i][a])) if a.any() else np.empty((0, 2)))
        risky = m["alive"][i] & (pd[i] > 0.25)
        glow.set_offsets(
            np.column_stack(to_px(m["x"][i][risky], m["y"][i][risky])) if risky.any() else np.empty((0, 2))
        )
        live_e = np.flatnonzero(act[i])
        ring.set_offsets(np.column_stack(to_px(ax_[i][live_e], ay_[i][live_e])) if len(live_e) else np.empty((0, 2)))
        new = np.flatnonzero((starts <= ticks[i]) & (starts > ticks[i] - 4 * fl.TICK_RATE))
        star.set_offsets(np.column_stack(to_px(sx[new], sy[new])) if len(new) else np.empty((0, 2)))
        live.set_text(f"{len(live_e)} fight{'s' if len(live_e) != 1 else ''} under way" if len(live_e) else "")
        status.set_text(f"new fight within 15 s: {pa[i] * 100:.0f}%")
        cursor.set_xdata([t_s[i] / 60] * 2)
        clock.set_text(f"{int(t_s[i] // 60):02d}:{int(t_s[i] % 60):02d}")
        info.set_text(
            f"match {mid}  |  {int((m['alive'][i] & m['team'][i]).sum())} v {int((m['alive'][i] & ~m['team'][i]).sum())} alive"
        )
        fig.canvas.draw()
        enc.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
    enc.stdin.close()
    enc.wait()
    print(f"wrote {args.video}: match {mid}, {len(ticks)} frames")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--matches", default="data/matches")
    ap.add_argument("--minimap", default="assets/Map_colored.png")
    ap.add_argument("--out", default="renders")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--video", default="", help="also write a whole-match video of one held-out match")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net, ck = load_model(args.model, dev)
    centers = ck["centers"]

    mm = np.asarray(Image.open(args.minimap).convert("RGBA"))
    H, W = mm.shape[:2]
    inside = mm[..., 3] > 0
    dim = mm.copy()
    dim[..., :3] = (dim[..., :3] * 0.55).astype(np.uint8)
    py, px = np.mgrid[0:H, 0:W]
    wx, wy = (px - MM_BX) / MM_AX, (py - MM_BY) / MM_AY
    gi = ((wy / nnp.EXTENT + 1) / 2 * nnp.GRID - 0.5, (wx / nnp.EXTENT + 1) / 2 * nnp.GRID - 0.5)  # row (y), col (x)
    gauss = np.stack([np.exp(-((wx - c[0]) ** 2 + (wy - c[1]) ** 2) / (2 * 1800.0**2)) for c in centers]).astype(
        np.float32
    )

    def heat_img(density, any_p):
        return map_coordinates(density.reshape(nnp.GRID, nnp.GRID) * any_p, gi, order=1, cval=0.0).astype(np.float32)

    # Held-out fights: the biggest fight (most kills, after 100 s) in each of the first few held-out matches.
    picks = []
    for mid in ck["test_ids"]:
        d = os.path.join(args.matches, str(mid))
        m = ff.load_match(d)
        if m is None:
            continue
        if ck["args"].get("extra"):
            m["extra"] = pe.load_extra(d, m)
        eng = ce.snapshot_engagements(m) if ck["args"]["events"] == "snapshots" else fl.load_engagements(d)
        big = eng.filter(pl.col("start_tick") > 6000).sort("kills", descending=True)
        if len(big):
            picks.append((mid, m, eng, big.row(0, named=True)))
        if len(picks) == args.n:
            break

    frames = []
    for mid, m, eng, fight in picks:
        pz, pa, ph, _ = predict_match(net, ck, m, eng, dev)
        act, ax_, ay_ = fl.current_positions(eng, m["tick"])
        for lead in (15, 8, 2):
            ti = int(np.abs(m["tick"] - (fight["start_tick"] - lead * fl.TICK_RATE)).argmin())
            frames.append(
                {"mid": mid, "m": m, "fight": fight, "lead": lead, "ti": ti, "p_any": pa[ti],
                 "heat": heat_img(ph[ti], pa[ti]), "zone": np.tensordot(pz[ti], gauss, axes=1),
                 "rings": np.column_stack([ax_[ti][act[ti]], ay_[ti][act[ti]]])}
            )  # fmt: skip
    vmax_h = np.percentile([f["heat"].max() for f in frames], 90)
    vmax_z = np.percentile([f["zone"].max() for f in frames], 90)

    def draw(ax, f, key, vmax):
        m, ti = f["m"], f["ti"]
        ax.imshow(dim)
        h = f[key]
        ax.imshow(np.ma.masked_where(~inside, h), cmap="inferno", vmin=0, vmax=vmax,
                  alpha=np.clip(h / vmax, 0, 1) ** 0.7 * 0.9 * inside)  # fmt: skip
        for mask, fc, ec in ((m["team"][ti], "white", "black"), (~m["team"][ti], "black", "white")):
            a = m["alive"][ti] & mask
            ax.scatter(*to_px(m["x"][ti][a], m["y"][ti][a]), s=70, c=fc, edgecolors=ec, linewidths=2, zorder=3)
        if len(f["rings"]):
            ax.scatter(
                *to_px(f["rings"][:, 0], f["rings"][:, 1]),
                s=1300,
                facecolors="none",
                edgecolors="#ff3b3b",
                linewidths=3,
                zorder=4,
            )
        ax.scatter(
            *to_px(f["fight"]["x"], f["fight"]["y"]),
            marker="*",
            s=480,
            c="#40ff7a",
            edgecolors="black",
            linewidths=1.5,
            zorder=5,
        )
        ax.set_axis_off()

    os.makedirs(args.out, exist_ok=True)
    fig, axes = plt.subplots(len(picks), 3, figsize=(15, 5.6 * len(picks)), facecolor="#0b0e11")
    for ax, f in zip(axes.ravel(), frames):
        draw(ax, f, "heat", vmax_h)
        ax.set_title(
            f"{f['lead']}s before   P(fight in 15 s) = {f['p_any']:.2f}\nmatch {f['mid']}", color="white", fontsize=12
        )
    fig.suptitle(
        "Transformer heat map of where the next fight starts | red ring = fight under way | green star = the fight that follows",
        color="white",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(args.out, "nn_heat.png"), dpi=75, facecolor=fig.get_facecolor())

    eight = [f for f in frames if f["lead"] == 8]
    fig, axes = plt.subplots(len(eight), 2, figsize=(10, 5.6 * len(eight)), facecolor="#0b0e11")
    for row, f in zip(np.atleast_2d(axes), eight):
        draw(row[0], f, "zone", vmax_z)
        row[0].set_title("zone head, drawn as blobs", color="white", fontsize=12)
        draw(row[1], f, "heat", vmax_h)
        row[1].set_title(f"heat head   (match {f['mid']}, 8s before)", color="white", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "nn_vs_zones.png"), dpi=75, facecolor=fig.get_facecolor())
    print("wrote", os.path.join(args.out, "nn_heat.png"), "and", os.path.join(args.out, "nn_vs_zones.png"))
    if args.video:
        make_video(net, ck, args, dev, mm, dim, inside, gi)


if __name__ == "__main__":
    main()
