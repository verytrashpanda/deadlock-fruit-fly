"""Prototype: one temporal transformer with several heads, to compare against the tree models.

Input is the last K snapshots (K = 5, 10 s). Per snapshot there are 12 player tokens (position, health, souls, level,
kills, deaths, hero) and one global token (structures, active fights, Mid Boss, timers). Twelve learned zone queries
attend to everything. Heads:
  zone    P(a fight starts in zone z within 15 s)   -> compared with fight_heatmap.py
  die     P(player dies within 10 s)                -> compared with player_model.py
Same match split as the tree models (seed 0, 100 held-out). Training matches are also used rotated 180 degrees.

    python nn_prototype.py data/matches
"""

import argparse
import glob
import os
import time

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import log_loss, roc_auc_score
from torch import nn

import combat_events as ce
import fight_features as ff
import fight_labels as fl
import player_extra as pe

K_WIN = 5
GRID = 32  # heat map cells per side
EXTENT = 10000.0
M_ONSET = 4  # fights that can start inside one prediction horizon
SIGMA_T = 1500.0  # blur of the target location
FOURIER = 0
EXTRA_DROP = (
    set()
)  # extra feature names to leave out (for ablations)  # number of octaves of sin/cos position features (0 = off)
HORIZON_Z = 15.0
HORIZON_D = 10.0
G_PREFIXES = (
    "n_active", "active_zone", "struct_a_zone", "struct_b_zone", "struct_hit_zone", "walker_alive", "barracks_alive",
    "shrine_alive", "patron_hp", "boss_alive", "boss_hit",
)  # fmt: skip
G_LOG = ("since_last_onset_s", "boss_since_event_s")


def player_features(m):
    team = np.where(m["team"], 1.0, -1.0)
    souls = m["souls"]
    nw = m["nw"]

    def lag(a, k=1):
        return np.concatenate([np.repeat(a[:1], k, 0), a[:-k]])

    f = [
        m["x"] / 1e4, m["y"] / 1e4, m["hp"], m["alive"].astype(np.float32), team,
        (souls - souls.mean(1, keepdims=True)) / 5e3, (nw - nw.mean(1, keepdims=True)) / 1e4, m["level"] / 30.0,
        m["kills"] / 10.0, m["deaths"] / 10.0, np.clip((m["dmg"] - lag(m["dmg"])) / 500.0, 0, 10),
    ]  # fmt: skip
    if "extra" in m:
        f += [m["extra"][k] for k in pe.NAMES if k not in EXTRA_DROP]
    if FOURIER:
        for c in (m["x"] / 1e4, m["y"] / 1e4):
            for j in range(FOURIER):
                f += [np.sin(np.pi * (2**j) * c), np.cos(np.pi * (2**j) * c)]
    return np.stack(f, -1).astype(np.float32)


def prep_match(m, eng, centers):
    tick = m["tick"]
    n = len(tick)
    X, names = ff.derive(m, centers, eng)
    idx = [i for i, k in enumerate(names) if k.startswith(G_PREFIXES) or k in G_LOG or k in ("game_s", "cycle_s")]
    G = X[:, idx].copy()
    gnames = [names[i] for i in idx]
    for j, nm in enumerate(gnames):
        if nm in G_LOG:
            G[:, j] = np.log1p(np.minimum(G[:, j], 600.0))
        elif nm == "game_s":
            G[:, j] /= 2000.0
        elif nm == "cycle_s":
            G[:, j] /= 300.0
    yz, full = fl.onset_labels(tick, eng, centers, HORIZON_Z)
    h = int(HORIZON_D * fl.TICK_RATE)
    fut = np.minimum(np.searchsorted(tick, tick + h, side="left"), n - 1)
    ok = tick + h <= tick.max()
    yd = m["deaths"][fut] > m["deaths"]
    dvalid = m["alive"] & ok[:, None]
    h15 = int(HORIZON_Z * fl.TICK_RATE)
    ox = np.zeros((n, M_ONSET), np.float32)
    oy = np.zeros((n, M_ONSET), np.float32)
    on = np.zeros((n, M_ONSET), bool)
    cnt = np.zeros(n, int)
    for st, ex, ey in zip(eng["start_tick"].to_numpy(), eng["x"].to_numpy(), eng["y"].to_numpy()):
        sel = np.flatnonzero((tick >= st - h15) & (tick < st) & (cnt < M_ONSET))
        ox[sel, cnt[sel]], oy[sel, cnt[sel]], on[sel, cnt[sel]] = ex, ey, True
        cnt[sel] += 1
    return {
        "ox": ox, "oy": oy, "on": on,
        "P": player_features(m), "hero": m["hero"], "G": G.astype(np.float32), "yz": yz, "full": full, "yd": yd,
        "dvalid": dvalid, "active": G[:, gnames.index("n_active")] > 0,
    }, gnames  # fmt: skip


def stack(parts):
    starts = np.cumsum([0] + [len(p["full"]) for p in parts])[:-1]
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out["first"] = np.concatenate([np.full(len(p["full"]), s) for p, s in zip(parts, starts)])
    return out


class Net(nn.Module):
    def __init__(self, fp, gd, n_hero, centers, d=96, layers=3, heads=4, heat=False, detach_heat=False):
        super().__init__()
        self.heat = heat
        self.detach_heat = detach_heat
        self.k = K_WIN
        self.p_proj = nn.Linear(fp, d)
        self.g_proj = nn.Linear(gd, d)
        self.hero = nn.Embedding(n_hero, d)
        self.t_emb = nn.Embedding(K_WIN, d)
        self.kind = nn.Embedding(3, d)  # player / global / zone query
        self.q = nn.Parameter(torch.randn(len(centers), d) * 0.02)
        self.q_pos = nn.Linear(2, d)
        self.register_buffer("centers", torch.tensor(centers / 1e4, dtype=torch.float32))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.zone_head = nn.Linear(d, 1)
        self.die_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        if heat:
            self.any_head = nn.Linear(d, 1)
            xs = (np.arange(GRID) + 0.5) / GRID * 2 - 1
            gx, gy = np.meshgrid(xs, xs)
            cells = np.stack([gx.ravel(), gy.ravel()], -1)  # in map units / EXTENT
            feats = [cells]
            for j in range(4):
                feats += [np.sin(np.pi * 2**j * cells), np.cos(np.pi * 2**j * cells)]
            self.register_buffer("cell_feat", torch.tensor(np.concatenate(feats, -1), dtype=torch.float32))
            self.cell_q = nn.Sequential(nn.Linear(self.cell_feat.shape[1], d), nn.GELU(), nn.Linear(d, d))
            self.cross = nn.MultiheadAttention(d, heads, batch_first=True)
            self.cross_ln = nn.LayerNorm(d)
            self.cross_mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
            self.heat_out = nn.Linear(d, 1)

    def forward(self, P, hero, G):
        """P (B, K, 12, fp), hero (B, 12), G (B, K, gd) -> zone logits (B, Z), die logits (B, 12)."""
        B, K, N, _ = P.shape
        t = torch.arange(K, device=P.device)
        pt = self.p_proj(P) + self.hero(hero)[:, None] + self.t_emb(t)[None, :, None, :] + self.kind.weight[0]
        gt = self.g_proj(G) + self.t_emb(t)[None] + self.kind.weight[1]
        qt = (self.q + self.q_pos(self.centers) + self.kind.weight[2])[None].expand(B, -1, -1)
        x = torch.cat([pt.reshape(B, K * N, -1), gt, qt], 1)
        x = self.norm(self.enc(x))
        zone = self.zone_head(x[:, K * N + K :]).squeeze(-1)
        last = x[:, : K * N].reshape(B, K, N, -1)[:, -1]
        if not self.heat:
            return zone, self.die_head(last).squeeze(-1), None, None
        xh = x.detach() if self.detach_heat else x
        any_logit = self.any_head(xh[:, K * N : K * N + K].mean(1)).squeeze(-1)
        q = self.cell_q(self.cell_feat)[None].expand(B, -1, -1)
        a, _ = self.cross(q, xh, xh, need_weights=False)
        hq = self.cross_ln(q + a)
        hq = hq + self.cross_mlp(hq)
        return zone, self.die_head(last).squeeze(-1), any_logit, self.heat_out(hq).squeeze(-1)


def window_idx(first, g):
    """Indices of the K snapshots ending at g, clamped to the start of the match."""
    ks = np.arange(K_WIN - 1, -1, -1)
    return np.maximum(g[:, None] - ks[None], first[g][:, None])


def batches(D, order, bs, dev, gmean, gstd, hero_map):
    for s in range(0, len(order), bs):
        g = order[s : s + bs]
        w = window_idx(D["first"], g)
        P = torch.from_numpy(D["P"][w]).to(dev)
        G = torch.from_numpy((D["G"][w] - gmean) / gstd).to(dev)
        hero = torch.from_numpy(hero_map[D["hero"][g]]).to(dev)
        yield g, P, hero, G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("matches")
    ap.add_argument("--zones", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--limit-matches", type=int, default=0)
    ap.add_argument("--no-rotate", action="store_true")
    ap.add_argument("--window", type=int, default=5, help="snapshots of history (2 s each)")
    ap.add_argument("--fourier", type=int, default=0, help="octaves of sin/cos position features")
    ap.add_argument("--d", type=int, default=96, help="model width")
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heat-w", type=float, default=0.2, help="loss weight of the heat map head")
    ap.add_argument("--any-w", type=float, default=1.0, help="loss weight of the any-fight head")
    ap.add_argument(
        "--extra", action="store_true", help="add respawn, combat, ultimate and other unused player columns"
    )
    ap.add_argument("--extra-drop", default="", help="comma-separated extra feature names to leave out")
    ap.add_argument("--heat", action="store_true", help="add the continuous heat-map head")
    ap.add_argument("--events", choices=("parser", "snapshots"), default="parser", help="how fights are defined")
    ap.add_argument("--seed", type=int, default=0, help="initialisation and batch order; the match split never changes")
    ap.add_argument("--split-seed", type=int, default=0, help="match split and zones (keep 0 to stay comparable)")
    ap.add_argument(
        "--heat-detach", action="store_true", help="heat head reads the trunk without sending gradients to it"
    )
    ap.add_argument("--auto-weights", action="store_true", help="learn the task loss weights (uncertainty weighting)")
    ap.add_argument("--skip-test", action="store_true", help="do not evaluate the held-out matches (for sweeps)")
    ap.add_argument("--save", default="", help="save the trained model and what is needed to use it")
    ap.add_argument("--out", default="", help="write the configuration and results to this JSON file")
    args = ap.parse_args()
    global K_WIN, FOURIER, EXTRA_DROP
    K_WIN, FOURIER = args.window, args.fourier
    EXTRA_DROP = set(filter(None, args.extra_drop.split(",")))
    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    data = {}
    for d in sorted(glob.glob(os.path.join(args.matches, "*"))):
        if not os.path.exists(os.path.join(d, "meta.parquet")):
            continue
        m = ff.load_match(d)
        if m is not None:
            if args.extra:
                m["extra"] = pe.load_extra(d, m)
            eng = ce.snapshot_engagements(m) if args.events == "snapshots" else fl.load_engagements(d)
            data[int(os.path.basename(d))] = (m, eng)
        if args.limit_matches and len(data) >= args.limit_matches:
            break
    mids = np.array(sorted(data))
    np.random.default_rng(args.split_seed).shuffle(mids)
    n_hold = min(100, len(mids) // 5)
    test_ids, train_ids = mids[:n_hold].tolist(), mids[n_hold:].tolist()
    val_ids, train_ids = train_ids[:60], train_ids[60:]
    print(f"{len(mids)} matches: {len(train_ids)} train / {len(val_ids)} val / {len(test_ids)} held out; device {dev}")

    rot = {} if args.no_rotate else {i: ff.rotate180(*data[i]) for i in train_ids}
    pts = np.concatenate(
        [data[i][1][["x", "y"]].to_numpy() for i in train_ids] + [rot[i][1][["x", "y"]].to_numpy() for i in rot]
    )
    centers = KMeans(args.zones, n_init=5, random_state=args.split_seed).fit(pts).cluster_centers_

    t0 = time.time()
    tr_parts = [prep_match(*data[i], centers)[0] for i in train_ids] + [prep_match(*rot[i], centers)[0] for i in rot]
    va_parts = [prep_match(*data[i], centers)[0] for i in val_ids]
    te_parts, _gnames = zip(*[prep_match(*data[i], centers) for i in test_ids])
    TR, VA, TE = stack(tr_parts), stack(va_parts), stack(list(te_parts))
    print(
        f"prepared in {time.time() - t0:.0f}s: train snapshots {len(TR['full'])}, val {len(VA['full'])}, test {len(TE['full'])}"
    )

    flat = TR["G"]
    gmean, gstd = flat.mean(0), flat.std(0) + 1e-3
    heroes = np.unique(TR["hero"])
    hero_map = np.zeros(1000, dtype=np.int64)
    hero_map[heroes] = np.arange(1, len(heroes) + 1)
    net = Net(
        TR["P"].shape[-1],
        TR["G"].shape[-1],
        len(heroes) + 1,
        centers,
        d=args.d,
        layers=args.layers,
        heat=args.heat,
        detach_heat=args.heat_detach,
    ).to(dev)
    print(f"parameters: {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M")
    log_var = nn.Parameter(torch.zeros(4, device=dev))  # one per task: zone, die, heat, any
    opt = torch.optim.AdamW(
        list(net.parameters()) + ([log_var] if args.auto_weights else []), lr=args.lr, weight_decay=0.01
    )
    total = args.epochs * ((len(TR["full"]) + args.bs - 1) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total, pct_start=0.1)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    cells_np = net.cell_feat[:, :2].cpu().numpy() * EXTENT if args.heat else None
    cells_t = torch.tensor(cells_np, dtype=torch.float32, device=dev) if args.heat else None
    if args.heat:
        cell_zone = ((cells_np[:, None, :] - centers[None]) ** 2).sum(-1).argmin(1)
        zone_cells = np.bincount(cell_zone, minlength=len(centers)).clip(min=1)

    def heat_target(ox, oy, on):
        """Gaussian blobs around the fights that start in the horizon, normalised over the grid. (B, cells)"""
        d2 = (cells_t[None, :, 0:1] - ox[:, None, :]) ** 2 + (cells_t[None, :, 1:2] - oy[:, None, :]) ** 2
        w = (torch.exp(-d2 / (2 * SIGMA_T**2)) * on[:, None, :]).sum(-1)
        return w / w.sum(1, keepdim=True).clamp(min=1e-9)

    def evaluate(D):
        net.eval()
        order = np.arange(len(D["full"]))
        pz = np.zeros((len(order), len(centers)), np.float32)
        pd = np.zeros((len(order), 12), np.float32)
        pa = np.zeros(len(order), np.float32)
        ph = np.zeros((len(order), GRID * GRID), np.float16) if args.heat else None
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            for g, P, hero, G in batches(D, order, 1024, dev, gmean, gstd, hero_map):
                z, dd, al, hl = net(P, hero, G)
                pz[g] = torch.sigmoid(z.float()).cpu().numpy()
                pd[g] = torch.sigmoid(dd.float()).cpu().numpy()
                if args.heat:
                    pa[g] = torch.sigmoid(al.float()).cpu().numpy()
                    ph[g] = torch.softmax(hl.float(), -1).cpu().numpy().astype(np.float16)
        net.train()
        return pz, pd, pa, ph

    def heat_scores(H, D, rows):
        """Where the fight starts: mass near it, distance of the peak, and cross-entropy against the blurred target."""
        ox, oy, on = (torch.from_numpy(D[k][rows]).to(dev) for k in ("ox", "oy", "on"))
        near_mass, dist_peak, ce = [], [], []
        for s0 in range(0, len(rows), 2048):
            sl = slice(s0, s0 + 2048)
            h = torch.from_numpy(H[sl].astype(np.float32)).to(dev)
            d2 = (cells_t[None, :, 0:1] - ox[sl, None, :]) ** 2 + (cells_t[None, :, 1:2] - oy[sl, None, :]) ** 2
            d2 = torch.where(on[sl, None, :], d2, torch.full_like(d2, 1e18))
            nearest = d2.min(-1).values  # (B, cells)
            near_mass.append((h * (nearest < 2000.0**2)).sum(1).cpu().numpy())
            dist_peak.append(nearest.gather(1, h.argmax(1, keepdim=True)).sqrt().squeeze(1).cpu().numpy())
            t = heat_target(ox[sl], oy[sl], on[sl])
            ce.append(-(t * torch.log(h.clamp(min=1e-9))).sum(1).cpu().numpy())
        return np.mean(np.concatenate(near_mass)), np.median(np.concatenate(dist_peak)), np.mean(np.concatenate(ce))

    def metrics(D, pz, pd, pa, ph, baselines=None):
        full = D["full"]
        y, p = D["yz"][full], pz[full]
        ll = np.mean([log_loss(y[:, k], np.clip(p[:, k], 1e-6, 1 - 1e-6)) for k in range(y.shape[1])])
        auc_z = np.mean([roc_auc_score(y[:, k], p[:, k]) for k in range(y.shape[1]) if 0 < y[:, k].sum() < len(y)])
        any_y, any_p = y.any(1), 1 - np.prod(1 - p, axis=1)
        auc_any = roc_auc_score(any_y, any_p)
        act = D["active"][full]
        out = {"zone log loss": ll, "mean zone AUC": auc_z, "any-onset AUC": auc_any}
        for name, mask in (("quiet", ~act), ("in fight", act)):
            sel = any_y & mask
            rk = (-p[sel]).argsort(1)
            for n in (1, 3):
                out[f"top-{n} {name}"] = np.mean(np.take_along_axis(y[sel], rk[:, :n], 1).any(1))
        v = D["dvalid"]
        out["die AUC"] = roc_auc_score(D["yd"][v], pd[v])
        if args.heat:
            out["any-onset AUC (any head)"] = roc_auc_score(any_y, pa[full])
            rows = np.flatnonzero(full)[any_y]
            nm, dp, ce = heat_scores(ph[rows], D, rows)
            out["heat: mass within 2000 units"], out["heat: peak distance (median)"], out["heat: cross-entropy"] = (
                nm,
                dp,
                ce,
            )
            q = pz[rows] / pz[rows].sum(1, keepdims=True)
            zh = (q[:, cell_zone] / zone_cells[cell_zone]).astype(np.float32)
            nm, dp, ce = heat_scores(zh, D, rows)
            (
                out["zone-head as heat: mass within 2000"],
                out["zone-head as heat: peak distance"],
                out["zone-head as heat: cross-entropy"],
            ) = nm, dp, ce
            if baselines is not None:
                pr = np.tile(baselines, (len(rows), 1)).astype(np.float32)
                nm, dp, ce = heat_scores(pr, D, rows)
                (
                    out["prior heat: mass within 2000"],
                    out["prior heat: peak distance"],
                    out["prior heat: cross-entropy"],
                ) = nm, dp, ce
        return out

    prior_heat = None
    if args.heat:  # average target over training fights: where fights start regardless of the state
        pos = np.flatnonzero(TR["full"] & TR["on"].any(1))
        pos = np.random.default_rng(0).choice(pos, min(100000, len(pos)), replace=False)
        acc = np.zeros(GRID * GRID)
        for s0 in range(0, len(pos), 4096):
            r = pos[s0 : s0 + 4096]
            t = heat_target(*(torch.from_numpy(TR[k][r]).to(dev) for k in ("ox", "oy", "on")))
            acc += t.sum(0).cpu().numpy()
        prior_heat = acc / acc.sum()

    best, best_state, best_mv = 1e9, None, None
    train_idx = np.flatnonzero(TR["full"] | TR["dvalid"].any(1))
    for ep in range(args.epochs):
        t0 = time.time()
        order = np.random.default_rng(1000 * args.seed + ep).permutation(train_idx)
        tot = 0.0
        for g, P, hero, G in batches(TR, order, args.bs, dev, gmean, gstd, hero_map):
            yz = torch.from_numpy(TR["yz"][g].astype(np.float32)).to(dev)
            fz = torch.from_numpy(TR["full"][g].astype(np.float32)).to(dev)
            yd = torch.from_numpy(TR["yd"][g].astype(np.float32)).to(dev)
            vd = torch.from_numpy(TR["dvalid"][g].astype(np.float32)).to(dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                z, dd, al, hl = net(P, hero, G)
            lz = (bce(z.float(), yz).mean(1) * fz).sum() / fz.sum().clamp(min=1)
            ld = (bce(dd.float(), yd) * vd).sum() / vd.sum().clamp(min=1)
            terms = [lz, ld]
            if args.heat:
                ox, oy, on = (torch.from_numpy(TR[k][g]).to(dev) for k in ("ox", "oy", "on"))
                anyy = on.any(1).float()
                t = heat_target(ox, oy, on)
                pos = fz * anyy
                lh = (-(t * torch.log_softmax(hl.float(), -1)).sum(1) * pos).sum() / pos.sum().clamp(min=1)
                la = (bce(al.float(), anyy) * fz).sum() / fz.sum().clamp(min=1)
                terms += [lh, la]
            if args.auto_weights:
                loss = sum(0.5 * torch.exp(-log_var[i]) * t + 0.5 * log_var[i] for i, t in enumerate(terms))
            else:
                w = [1.0, 0.5, args.heat_w, args.any_w]
                loss = sum(w[i] * t for i, t in enumerate(terms))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(g)
        mv = metrics(VA, *evaluate(VA), baselines=None)
        print(
            f"epoch {ep + 1}: train loss {tot / len(order):.4f}  val zone log loss {mv['zone log loss']:.4f}  val die AUC {mv['die AUC']:.4f}"
            + (f"  val heat CE {mv['heat: cross-entropy']:.3f}" if args.heat else "")
            + f"  ({time.time() - t0:.0f}s)",
            flush=True,
        )
        if mv["zone log loss"] < best:
            best, best_state, best_mv = mv["zone log loss"], {k: v.clone() for k, v in net.state_dict().items()}, mv
    net.load_state_dict(best_state)
    if args.save:
        torch.save(
            {
                "state": best_state, "args": vars(args), "centers": centers, "gmean": gmean, "gstd": gstd,
                "hero_map": hero_map, "n_hero": len(heroes) + 1, "fp": TR["P"].shape[-1], "gd": TR["G"].shape[-1],
                "test_ids": test_ids, "val_ids": val_ids,
            },
            args.save,
        )  # fmt: skip
    mt = None if args.skip_test else metrics(TE, *evaluate(TE), baselines=prior_heat)
    print("VALIDATION (best epoch):")
    for k, v in best_mv.items():
        print(f"  {k:36s} {v:.4f}")
    if mt is not None:
        print("HELD-OUT (best validation epoch):")
        for k, v in mt.items():
            print(f"  {k:36s} {v:.4f}")
    if args.out:
        import json

        with open(args.out, "w") as f:
            json.dump({"config": vars(args), "validation": {k: float(v) for k, v in best_mv.items()},
                       "held_out": None if mt is None else {k: float(v) for k, v in mt.items()}}, f, indent=1)  # fmt: skip


if __name__ == "__main__":
    main()
