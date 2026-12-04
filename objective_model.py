"""Objectives: will a structure or the Mid Boss fall soon, and does winning a fight turn into an objective?

Three models, all from current-tick state:
  structures  P(a Walker, Guardian or Shrine is destroyed within 60 s), per standing structure
  mid boss    P(the Mid Boss is killed within 60 s) while it is up
  conversion  P(a team destroys a structure between now and 60 s after a fight ends), given who wins the fight

The conversion model takes the fight winner as an input, so it answers "if white wins this fight, how likely is an
objective; if black wins?". Combined with the fight outcome model that gives an expected conversion. Patrons are
excluded (their fall ends the game, which the win model covers). The Mid Boss kill is not attributed to a team.

    python objective_model.py data/matches
"""

import argparse
import glob
import os

import lightgbm as lgb
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

import fight_features as ff
import fight_labels as fl
import fight_outcome as fout

H_OBJ = 60 * fl.TICK_RATE
TYPES = ("walker", "barracks", "shrine")
FAR = 30000.0


def _asof(ticks, vals, t, default):
    idx = np.searchsorted(ticks, t, side="right") - 1
    return np.where(idx >= 0, vals[np.maximum(idx, 0)], default)


def _death_tick(st):
    z = np.flatnonzero(st["hp"] <= 0)
    return int(st["ticks"][z[0]]) if len(z) else None


def _structs(m):
    return [s for s in m["obj"]["structs"] if s["type"] in TYPES]


def struct_state(m):
    """hp fraction per structure over time (n, S) and owner / type arrays; 0 once destroyed."""
    tick = m["tick"]
    sts = _structs(m)
    frac = np.zeros((len(tick), len(sts)), np.float32)
    for j, st in enumerate(sts):
        hp = _asof(st["ticks"], st["hp"], tick, st["hp"][0])
        mh = np.maximum(_asof(st["ticks"], st["mhp"], tick, st["mhp"][0]), 1)
        frac[:, j] = hp / mh
    return sts, frac


def structure_rows(m, eng, horizon_ticks=H_OBJ):
    """One row per (snapshot, standing structure) with a full horizon. Returns X, y, type_code, names, index."""
    tick = m["tick"]
    n = len(tick)
    x, y, alive, team, nw, level = m["x"], m["y"], m["alive"], m["team"], m["nw"], m["level"]
    sts, frac = struct_state(m)
    up = frac > 0
    owner_a = np.array([s["is_a"] for s in sts])
    ty = np.array([TYPES.index(s["type"]) for s in sts])
    act, ex, ey = fl.current_positions(eng, tick)
    full = tick + horizon_ticks <= tick.max()
    Xs, ys, tys, idxs = [], [], [], []
    for j, st in enumerate(sts):
        hp_now = frac[:, j]
        sel = (hp_now > 0) & full
        if not sel.any():
            continue
        dtick = _death_tick(st)
        lab = np.zeros(n, bool) if dtick is None else (tick < dtick) & (dtick <= tick + horizon_ticks)
        mh = np.maximum(_asof(st["ticks"], st["mhp"], tick, st["mhp"][0]), 1)
        f6 = _asof(st["ticks"], st["hp"] / np.maximum(st["mhp"], 1), tick - 6 * fl.TICK_RATE, 1.0)
        f20 = _asof(st["ticks"], st["hp"] / np.maximum(st["mhp"], 1), tick - 20 * fl.TICK_RATE, 1.0)
        dmg = st["ticks"][1:][np.diff(st["hp"]) < 0]
        if len(dmg):
            k = np.searchsorted(dmg, tick, side="right") - 1
            since_hit = np.where(k >= 0, (tick - dmg[np.maximum(k, 0)]) / fl.TICK_RATE, 999.0)
        else:
            since_hit = np.full(n, 999.0)
        deff = team if st["is_a"] else ~team
        att = ~deff
        d = np.hypot(x - st["x"], y - st["y"])
        da = np.where(alive & att, d, np.inf).min(1)
        dd = np.where(alive & deff, d, np.inf).min(1)
        same_def = (up & (ty == ty[j]) & (owner_a == owner_a[j])).sum(1)
        same_att = (up & (ty == ty[j]) & (owner_a != owner_a[j])).sum(1)
        if act.shape[1]:
            dfight = np.where(act, np.hypot(ex - st["x"], ey - st["y"]), np.inf).min(1)
        else:
            dfight = np.full(n, np.inf)
        cols = {
            "type": np.full(n, ty[j]),
            "lane": np.full(n, st["lane"]),
            "hp_frac": hp_now,
            "hp_abs": hp_now * mh,
            "drop_6s": f6 - hp_now,
            "drop_20s": f20 - hp_now,
            "since_hit_s": since_hit,
            "att_alive": (alive & att).sum(1),
            "def_alive": (alive & deff).sum(1),
            "att_2500": ((d < 2500) & alive & att).sum(1),
            "def_2500": ((d < 2500) & alive & deff).sum(1),
            "att_4500": ((d < 4500) & alive & att).sum(1),
            "def_4500": ((d < 4500) & alive & deff).sum(1),
            "nearest_att": np.where(np.isfinite(da), da, FAR),
            "nearest_def": np.where(np.isfinite(dd), dd, FAR),
            "nw_diff_att": (nw * att).sum(1) - (nw * deff).sum(1),
            "level_diff_att": (level * att).sum(1) - (level * deff).sum(1),
            "same_type_def_up": same_def,
            "same_type_att_up": same_att,
            "fight_dist": np.where(np.isfinite(dfight), dfight, FAR),
            "n_active": act.sum(1),
            "game_s": tick / fl.TICK_RATE,
        }
        names = list(cols)
        Xs.append(np.column_stack([np.asarray(cols[c], np.float32)[sel] for c in names]))
        ys.append(lab[sel])
        tys.append(np.full(sel.sum(), ty[j]))
        idxs.append(np.column_stack([np.flatnonzero(sel), np.full(sel.sum(), j)]))
    if not Xs:
        return None
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(tys), names, np.vstack(idxs)


def boss_rows(m, horizon_ticks=H_OBJ):
    """Rows while the Mid Boss is up: label = it is killed within the horizon. Not attributed to a team."""
    tick = m["tick"]
    ob = m["obj"]
    ev_t, ev_spawn = ob["boss_events"]
    j = np.searchsorted(ev_t, tick, side="right") - 1
    up = np.where(j >= 0, ev_spawn[np.maximum(j, 0)], True)
    kills = ev_t[~ev_spawn]
    lab = (np.searchsorted(kills, tick + horizon_ticks, side="right") - np.searchsorted(kills, tick, side="right")) > 0
    since = np.where(j >= 0, (tick - ev_t[np.maximum(j, 0)]) / fl.TICK_RATE, 999.0)
    if ob["boss_hp"] is not None:
        b = ob["boss_hp"]
        bt, bh = b["tick"].to_numpy(), b["health"].to_numpy()
        mh = max(int(b["max_health"].max()), 1)
        hpf = _asof(bt, bh / mh, tick, 1.0)
        dmg = bt[1:][np.diff(bh) < 0]
        hit = (
            np.searchsorted(dmg, tick, side="right") - np.searchsorted(dmg, tick - 6 * fl.TICK_RATE, side="right")
        ) > 0
    else:
        hpf, hit = np.ones(len(tick)), np.zeros(len(tick), bool)
    d = np.hypot(m["x"], m["y"])
    alive, team = m["alive"], m["team"]
    cols = {
        "hp_frac": hpf,
        "hit_6s": hit,
        "since_event_s": since,
        "a_2500": ((d < 2500) & alive & team).sum(1),
        "b_2500": ((d < 2500) & alive & ~team).sum(1),
        "a_5000": ((d < 5000) & alive & team).sum(1),
        "b_5000": ((d < 5000) & alive & ~team).sum(1),
        "nw_abs_diff": np.abs((m["nw"] * team).sum(1) - (m["nw"] * ~team).sum(1)),
        "game_s": tick / fl.TICK_RATE,
    }
    sel = up & (tick + horizon_ticks <= tick.max())
    names = list(cols)
    return np.column_stack([np.asarray(cols[c], np.float32)[sel] for c in names]), lab[sel], names


def _struct_extras(m, ti, px, py, sts, frac, owner_a):
    """Per (row): nearest standing structure of each team to the fight, its health, and how many are close."""
    P = len(ti)
    out = {}
    for tag, own in (("a", True), ("b", False)):
        dmin = np.full(P, FAR)
        hmin = np.ones(P)
        near = np.zeros(P)
        for j, st in enumerate(sts):
            if owner_a[j] != own:
                continue
            upj = frac[ti, j] > 0
            dj = np.where(upj, np.hypot(st["x"] - px, st["y"] - py), FAR)
            better = dj < dmin
            hmin = np.where(better, frac[ti, j], hmin)
            dmin = np.where(better, dj, dmin)
            near += dj < 4000
        out[f"{tag}_struct_dist"] = dmin
        out[f"{tag}_struct_hp"] = hmin
        out[f"{tag}_struct_near4000"] = near
    return out


def conversion_rows(m, eng, decisive_only=True):
    """Decisive fight rows with a conversion label for each team. Returns dict or None."""
    r = fout.build_rows(m, eng, decisive_only=decisive_only)
    if r is None:
        return None
    X, Xs, a_wins, idx, names = r
    tick = m["tick"]
    _, ex, ey = fl.current_positions(eng, tick)
    ti, ej = idx[:, 0], idx[:, 1]
    px, py = ex[ti, ej], ey[ti, ej]
    sts, frac = struct_state(m)
    owner_a = np.array([s["is_a"] for s in sts])
    ext = _struct_extras(m, ti, px, py, sts, frac, owner_a)
    ea = np.column_stack(
        [
            ext[k]
            for k in (
                "a_struct_dist",
                "a_struct_hp",
                "a_struct_near4000",
                "b_struct_dist",
                "b_struct_hp",
                "b_struct_near4000",
            )
        ]
    )
    eb = ea[:, [3, 4, 5, 0, 1, 2]]
    deaths_a_owned = np.sort([t for t in (_death_tick(s) for s in sts if s["is_a"]) if t is not None])  # destroyed by b
    deaths_b_owned = np.sort(
        [t for t in (_death_tick(s) for s in sts if not s["is_a"]) if t is not None]
    )  # destroyed by a
    end = eng["end_tick"].to_numpy()[ej] + H_OBJ
    t0 = tick[ti]

    def took(deaths):
        return (np.searchsorted(deaths, end, side="right") - np.searchsorted(deaths, t0, side="right")) > 0

    return {
        "X": np.hstack([X, ea]).astype(np.float32),
        "Xs": np.hstack([Xs, eb]).astype(np.float32),
        "a_wins": a_wins,
        "conv_a": took(deaths_b_owned),
        "conv_b": took(deaths_a_owned),
        "idx": idx,
        "names": names
        + ["a_struct_dist", "a_struct_hp", "a_struct_near4000", "b_struct_dist", "b_struct_hp", "b_struct_near4000"],
    }


class ConversionModel:
    """P(this team takes a structure by 60 s after the fight ends | features, fight winner)."""

    def __init__(self, seed=0):
        self.m = lgb.LGBMClassifier(
            n_estimators=250, learning_rate=0.05, num_leaves=15, min_child_samples=200, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=seed,
        )  # fmt: skip

    @staticmethod
    def _stack(X, wins):
        return np.column_stack([X, wins.astype(np.float32)])

    def fit(self, rows):
        # Each row seen from both sides: team a (it wins if a_wins) and team b (it wins if not a_wins).
        Xa = self._stack(rows["X"], rows["a_wins"])
        Xb = self._stack(rows["Xs"], ~rows["a_wins"])
        self.m.fit(np.vstack([Xa, Xb]), np.r_[rows["conv_a"], rows["conv_b"]])
        return self

    def predict(self, X, Xs, p_a_wins):
        """Returns dict: P(a converts | a wins), P(a converts | a loses), likewise for b, and the expected values."""
        one, zero = np.ones(len(X)), np.zeros(len(X))
        a_if_win = self.m.predict_proba(self._stack(X, one))[:, 1]
        a_if_lose = self.m.predict_proba(self._stack(X, zero))[:, 1]
        b_if_win = self.m.predict_proba(self._stack(Xs, one))[:, 1]
        b_if_lose = self.m.predict_proba(self._stack(Xs, zero))[:, 1]
        return {
            "a_if_a_wins": a_if_win,
            "a_if_b_wins": a_if_lose,
            "b_if_b_wins": b_if_win,
            "b_if_a_wins": b_if_lose,
            "a_expected": p_a_wins * a_if_win + (1 - p_a_wins) * a_if_lose,
            "b_expected": (1 - p_a_wins) * b_if_win + p_a_wins * b_if_lose,
        }


def _lgb(seed, leaves=15, mc=200):
    return lgb.LGBMClassifier(
        n_estimators=250, learning_rate=0.05, num_leaves=leaves, min_child_samples=mc, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=seed,
    )  # fmt: skip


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
    print(f"{len(train_ids)} train / {len(test_ids)} held-out matches")

    # ---- structures ----
    def stack_struct(ids, stride):
        parts = [structure_rows(*data[i]) for i in ids]
        parts = [(p[0][::stride], p[1][::stride], p[2][::stride]) for p in parts if p is not None]
        return (
            np.vstack([p[0] for p in parts]),
            np.concatenate([p[1] for p in parts]),
            np.concatenate([p[2] for p in parts]),
        )

    Xtr, ytr, _ = stack_struct(train_ids, 3)
    Xte, yte, tte = stack_struct(test_ids, 1)
    names = structure_rows(*data[train_ids[0]])[3]
    print(f"\nSTRUCTURES: rows {len(Xtr)} / {len(Xte)}; fall within 60 s: {yte.mean():.4f} of held-out rows")
    sm = _lgb(args.seed).fit(Xtr, ytr)
    p = sm.predict_proba(Xte)[:, 1]
    hp_i = names.index("hp_frac")
    print(
        f"  AUC {roc_auc_score(yte, p):.4f}  log loss {log_loss(yte, p):.4f} (base rate {log_loss(yte, np.full(len(yte), ytr.mean())):.4f})   health-only AUC {roc_auc_score(yte, -Xte[:, hp_i]):.4f}"
    )
    for k, tn in enumerate(TYPES):
        sel = tte == k
        if sel.sum() and 0 < yte[sel].mean() < 1:
            print(
                f"  {tn:9s} rows {sel.sum():7d}  rate {yte[sel].mean():.4f}  AUC {roc_auc_score(yte[sel], p[sel]):.4f}"
            )
    print("  calibration (predicted -> actual):", end=" ")
    for lo, hi in ((0, 0.02), (0.02, 0.05), (0.05, 0.15), (0.15, 0.4), (0.4, 1.01)):
        sel = (p >= lo) & (p < hi)
        if sel.sum():
            print(f"[{lo:.2f}-{min(hi, 1):.2f}) n={sel.sum()} {p[sel].mean():.3f}->{yte[sel].mean():.3f}", end="; ")
    print()

    # ---- mid boss ----
    def stack_boss(ids):
        parts = [boss_rows(data[i][0]) for i in ids]
        return np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    Xb, yb = stack_boss(train_ids)
    Xbt, ybt = stack_boss(test_ids)
    print(f"\nMID BOSS: rows {len(Xb)} / {len(Xbt)}; killed within 60 s: {ybt.mean():.4f}")
    bm = _lgb(args.seed, leaves=7, mc=100).fit(Xb, yb)
    pb = bm.predict_proba(Xbt)[:, 1]
    print(
        f"  AUC {roc_auc_score(ybt, pb):.4f}  log loss {log_loss(ybt, pb):.4f} (base rate {log_loss(ybt, np.full(len(ybt), yb.mean())):.4f})"
    )

    # ---- fight -> objective conversion ----
    def stack_conv(ids):
        rows = [conversion_rows(*data[i]) for i in ids]
        rows = [r for r in rows if r is not None]
        return {
            k: (np.concatenate([r[k] for r in rows]) if k != "names" else rows[0][k])
            if k != "X" and k != "Xs" and k != "idx"
            else np.vstack([r[k] for r in rows])
            for k in rows[0]
        }

    ctr, cte = stack_conv(train_ids), stack_conv(test_ids)
    print(f"\nCONVERSION: decisive fight rows {len(ctr['X'])} / {len(cte['X'])}")
    winner_conv = np.where(cte["a_wins"], cte["conv_a"], cte["conv_b"])
    loser_conv = np.where(cte["a_wins"], cte["conv_b"], cte["conv_a"])
    print(
        f"  actual: the fight winner takes a structure within 60 s of the end in {winner_conv.mean():.3f} of rows; the loser in {loser_conv.mean():.3f}"
    )
    cm = ConversionModel(args.seed).fit(ctr)
    Xo, Xso, lo, *_ = fout.assemble(data, train_ids)
    om = fout.OutcomeModel(args.seed).fit(Xo, Xso, lo)
    p_a = om.predict(cte["X"][:, : len(cte["names"]) - 6], cte["Xs"][:, : len(cte["names"]) - 6])
    pr = cm.predict(cte["X"], cte["Xs"], p_a)
    # conditional on the true outcome
    cond = np.where(cte["a_wins"], pr["a_if_a_wins"], pr["a_if_b_wins"])
    print(
        f"  given the true winner: AUC for team a converting {roc_auc_score(cte['conv_a'], cond):.4f}  log loss {log_loss(cte['conv_a'], cond):.4f} (base {log_loss(cte['conv_a'], np.full(len(cond), cte['conv_a'].mean())):.4f})"
    )
    win_pred = np.where(cte["a_wins"], pr["a_if_a_wins"], pr["b_if_b_wins"])
    lose_pred = np.where(cte["a_wins"], pr["b_if_a_wins"], pr["a_if_b_wins"])
    print(
        f"  mean predicted: winner {win_pred.mean():.3f} (actual {winner_conv.mean():.3f}); loser {lose_pred.mean():.3f} (actual {loser_conv.mean():.3f})"
    )
    exp_a = pr["a_expected"]
    print(
        f"  not knowing the winner (using the fight outcome model): AUC for team a converting {roc_auc_score(cte['conv_a'], exp_a):.4f}  log loss {log_loss(cte['conv_a'], exp_a):.4f}"
    )
    print("  calibration given the true winner (team a view):", end=" ")
    for lo, hi in ((0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 1.01)):
        sel = (cond >= lo) & (cond < hi)
        if sel.sum():
            print(
                f"[{lo:.2f}-{min(hi, 1):.2f}) n={sel.sum()} {cond[sel].mean():.3f}->{cte['conv_a'][sel].mean():.3f}",
                end="; ",
            )
    print()
