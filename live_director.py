"""Live fight prediction: follow a match as it is played and predict where the next fight starts.

    python live_director.py --model data/nn_models/heat_extra.pt --match-id 148805845      # a running match
    python live_director.py --model data/nn_models/heat_extra.pt --replay data/ns_matches/142592828   # a saved one

Snapshots every 2 s (128 ticks) are built from the broadcast stream (or a parsed replay played back), the model is run
on the newest one, and one JSON line per prediction goes to stdout and optionally a file. Only what has happened up to
that snapshot is used: fights are detected from the snapshots themselves, not from the parser's team-fight table.
"""

import argparse
import json
import os
import threading
import time

import numpy as np
import polars as pl
import torch

import combat_events as ce
import fight_features as ff
import fight_labels as fl
import live_source as ls
import nn_prototype as nnp
import nn_render as nr
import player_extra as pe

STEP = 128  # ticks between snapshots (2 s)
P = "m_PlayerDataGlobal__"
PAWN_COLS = [
    "tick", "entity_index", "delta_type", "m_iHealth", "m_lifeState", "CBodyComponent__m_cellX", "CBodyComponent__m_cellY",
    "CBodyComponent__m_cellZ", "CBodyComponent__m_vecX", "CBodyComponent__m_vecY", "CBodyComponent__m_vecZ",
    "m_angEyeAngles__y", "m_flDeathTime", "m_flRespawnTime", "m_flLastSpawnTime", "m_sInCombat__m_flEndTime",
    "m_sInCombat__m_flLastDamageTime", "m_sPlayerDamageDealt__m_flLastDamageTime",
    "m_sPlayerDamageTaken__m_flLastDamageTime", "m_bInRegenerationZone", "m_bInItemShopZone",
]  # fmt: skip
CTRL_COLS = [
    "tick", "entity_index", "delta_type", "m_steamID", "m_iTeamNum", "m_hHeroPawn", P + "m_iLevel", P + "m_iHealthMax",
    P + "m_nHeroID", P + "m_iGold", P + "m_iGoldNetWorth", P + "m_iPlayerKills", P + "m_iDeaths", P + "m_iHeroDamage",
    P + "m_iLastHits", P + "m_bUltimateTrained", P + "m_flUltimateCooldownStart", P + "m_flUltimateCooldownEnd",
    P + "m_vecUpgrades",
]  # fmt: skip
OBJ_TABLES = {  # table -> objective_type
    "CNPC_Boss_Tier2": "walker",
    "CNPC_BarrackBoss": "barracks",
    "CCitadel_Destroyable_Building": "shrine",
    "CNPC_Boss_Tier3": "patron",
    "CNPC_MidBoss": "mid_boss",
}
OBJ_COLS = [
    "tick", "entity_index", "delta_type", "m_iHealth", "m_iMaxHealth", "m_iTeamNum", "CBodyComponent__m_cellX",
    "CBodyComponent__m_cellY", "CBodyComponent__m_vecX", "CBodyComponent__m_vecY",
]  # fmt: skip


def world(cell, vec):
    """World coordinate from the engine's (cell, offset) pair; fitted against structure positions in saved replays."""
    return (cell - 64) * 512.0 + vec


# ---------------------------------------------------------------- sources: yield (tick, players, objectives, boss events)


class ReplaySource:
    """Plays a parsed match back snapshot by snapshot, as if it were arriving live."""

    def __init__(self, d: str, speed: float = 0.0):
        self.p = pl.read_parquet(os.path.join(d, "players.parquet"))
        self.o = pl.read_parquet(os.path.join(d, "objectives.parquet"))
        self.mb = pl.read_parquet(os.path.join(d, "mid_boss.parquet"))
        self.speed = speed

    def frames(self):
        ticks = self.p["tick"].unique().sort().to_list()
        mb_done = 0
        o_sent = 0
        o = self.o.sort("tick")
        mb = self.mb.filter(pl.col("event").is_in(["spawned", "killed"])).sort("tick")
        for t in ticks:
            if self.speed:
                time.sleep(STEP / 64.0 / self.speed)
            ev = mb.filter(pl.col("tick") <= t).slice(mb_done)
            mb_done += len(ev)
            new_o = o.filter(pl.col("tick") <= t).slice(o_sent)
            o_sent += len(new_o)
            yield (
                t,
                self.p.filter(pl.col("tick") == t),
                new_o,
                ev,
            )


class ApiSource:
    """Follows a running match through the live query: one stream per entity table, merged on the tick."""

    def __init__(self, broadcast_url: str | None = None, match_id: int | None = None):
        self.args = {"broadcast_url": broadcast_url, "match_id": match_id}
        self.buf = {k: [] for k in ("pawn", "ctrl", *OBJ_TABLES)}
        self.last = dict.fromkeys(self.buf, 0)
        self.ended = dict.fromkeys(self.buf, False)
        self.error: Exception | None = None
        self.lock = threading.Lock()
        self.stop = threading.Event()
        tables = {"pawn": ("CCitadelPlayerPawn", PAWN_COLS), "ctrl": ("CCitadelPlayerController", CTRL_COLS)}
        tables |= {k: (k, OBJ_COLS + (["m_iLane"] if k != "CCitadel_Destroyable_Building" and k != "CNPC_MidBoss" else []))
                   for k in OBJ_TABLES}  # fmt: skip
        self.threads = [threading.Thread(target=self._read, args=(k, *v), daemon=True) for k, v in tables.items()]

    def _read(self, key, table, cols):
        try:
            for r in ls.stream(ls.select(table, cols), stop=self.stop, **self.args):
                with self.lock:
                    self.buf[key].append(r)
                    self.last[key] = r["tick"]
        except Exception as e:  # noqa: BLE001 - surfaced to the consumer
            self.error = e
        finally:
            self.ended[key] = True

    def close(self):
        self.stop.set()

    def frames(self):
        for t in self.threads:
            t.start()
        pawns: dict[int, dict] = {}
        ctrls: dict[int, dict] = {}
        objs: dict[int, dict] = {}
        next_snap = None
        while True:
            if self.error:
                raise self.error
            with self.lock:
                safe = min(self.last["pawn"], self.last["ctrl"])
                if all(self.ended[k] for k in ("pawn", "ctrl")):
                    safe = 1 << 60
                rows = []
                for key, buf in self.buf.items():
                    if key in ("pawn", "ctrl") or self.last[key] > 0 or self.ended[key]:
                        n = 0
                        while n < len(buf) and buf[n]["tick"] <= safe:
                            n += 1
                        rows += [(r["tick"], key, r) for r in buf[:n]]
                        del buf[:n]
            if not rows:
                if all(self.ended[k] for k in ("pawn", "ctrl")):
                    return
                time.sleep(0.25)
                continue
            rows.sort(key=lambda x: x[0])
            ev: list[tuple[int, str]] = []
            for tick, key, r in rows:
                if next_snap is None and len(ctrls) >= 12 and len(pawns) >= 12 and self._ready(ctrls, pawns):
                    next_snap = tick - tick % STEP + STEP
                while next_snap is not None and tick > next_snap:
                    snap = self._snapshot(next_snap, ctrls, pawns, objs)
                    if snap is not None:
                        yield (
                            next_snap,
                            *snap,
                            pl.DataFrame(ev, schema={"tick": pl.Int64, "event": pl.String}, orient="row"),
                        )
                        ev = []
                    next_snap += STEP
                if key == "pawn":
                    pawns.setdefault(r["entity_index"], {}).update({k: v for k, v in r.items() if v is not None})
                elif key == "ctrl":
                    ctrls.setdefault(r["entity_index"], {}).update({k: v for k, v in r.items() if v is not None})
                else:
                    e = r["entity_index"]
                    if r["delta_type"] == "delete":
                        if OBJ_TABLES[key] == "mid_boss":
                            ev.append((tick, "killed"))
                        objs.pop(e, None)
                        continue
                    if r["delta_type"] == "create" and OBJ_TABLES[key] == "mid_boss":
                        ev.append((tick, "spawned"))
                    st = objs.setdefault(e, {"type": OBJ_TABLES[key]})
                    st.update({k: v for k, v in r.items() if v is not None})

    @staticmethod
    def _ready(ctrls, pawns):
        n = 0
        for c in ctrls.values():
            if c.get("m_steamID") and (c.get("m_hHeroPawn", 0) & 0x3FFF) in pawns and c.get(P + "m_nHeroID"):
                n += 1
        return n == 12

    @staticmethod
    def _snapshot(tick, ctrls, pawns, objs):
        prow = []
        for c in ctrls.values():
            if not c.get("m_steamID"):
                continue
            pw = pawns.get(c.get("m_hHeroPawn", 0) & 0x3FFF)
            if pw is None or not c.get(P + "m_nHeroID"):
                continue
            up = c.get(P + "m_vecUpgrades") or []
            if isinstance(up, str):
                up = json.loads(up.replace("'", '"'))
            alive = pw.get("m_lifeState", 2) == 0
            prow.append(
                {
                    "tick": tick, "steam_id": int(c["m_steamID"]), "hero_id": c[P + "m_nHeroID"],
                    "x": world(pw["CBodyComponent__m_cellX"], pw["CBodyComponent__m_vecX"]),
                    "y": world(pw["CBodyComponent__m_cellY"], pw["CBodyComponent__m_vecY"]),
                    "z": world(pw.get("CBodyComponent__m_cellZ", 64), pw.get("CBodyComponent__m_vecZ", 0.0)),
                    "yaw": pw.get("m_angEyeAngles__y", 0.0),
                    "health": pw.get("m_iHealth", 0), "max_health": c.get(P + "m_iHealthMax", 1), "is_alive": alive,
                    "souls": c.get(P + "m_iGold", 0), "gold_net_worth": c.get(P + "m_iGoldNetWorth", 0),
                    "kills": c.get(P + "m_iPlayerKills", 0), "deaths": c.get(P + "m_iDeaths", 0),
                    "hero_damage": c.get(P + "m_iHeroDamage", 0), "level": c.get(P + "m_iLevel", 1),
                    "last_hits": c.get(P + "m_iLastHits", 0), "upgrade_ids": list(range(len(up))),
                    "has_ultimate_trained": bool(c.get(P + "m_bUltimateTrained", False)),
                    "ultimate_cooldown_start": c.get(P + "m_flUltimateCooldownStart", 0.0),
                    "ultimate_cooldown_end": c.get(P + "m_flUltimateCooldownEnd", 0.0),
                    "death_time": pw.get("m_flDeathTime", 0.0), "respawn_time": pw.get("m_flRespawnTime", 0.0),
                    "last_spawn_time": pw.get("m_flLastSpawnTime", 0.0),
                    "in_combat_end_time": pw.get("m_sInCombat__m_flEndTime", 0.0),
                    "in_combat_last_damage_time": pw.get("m_sInCombat__m_flLastDamageTime", 0.0),
                    "player_damage_dealt_last_damage_time": pw.get("m_sPlayerDamageDealt__m_flLastDamageTime", 0.0),
                    "player_damage_taken_last_damage_time": pw.get("m_sPlayerDamageTaken__m_flLastDamageTime", 0.0),
                    "in_item_shop": float(pw.get("m_bInItemShopZone", False)),
                    "in_regen_zone": float(pw.get("m_bInRegenerationZone", False)),
                }
            )  # fmt: skip
        if len(prow) != 12:
            return None
        orow = [
            {
                "tick": tick, "objective_type": o["type"], "team_num": o.get("m_iTeamNum", 0), "lane": o.get("m_iLane", 0),
                "health": o.get("m_iHealth", 0), "max_health": o.get("m_iMaxHealth", 0), "phase": 0,
                "x": world(o["CBodyComponent__m_cellX"], o["CBodyComponent__m_vecX"]),
                "y": world(o["CBodyComponent__m_cellY"], o["CBodyComponent__m_vecY"]), "z": 0.0, "entity_id": e,
                "entity_serial": 0,
            }
            for e, o in objs.items()
            if "CBodyComponent__m_cellX" in o and o.get("m_iMaxHealth")
        ]  # fmt: skip
        return pl.DataFrame(prow), pl.DataFrame(orow) if orow else None


# ---------------------------------------------------------------- director


class Director:
    def __init__(self, model_path: str, device: str | None = None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net, self.ck = nr.load_model(model_path, self.dev)
        self.players: list[pl.DataFrame] = []
        self.objs: list[pl.DataFrame] = []
        self.boss: list[pl.DataFrame] = []

    def add(self, players, objectives, boss_events):
        if not self.players and int((players["y"] > 0).sum()) != 6:
            return  # teams are read off the first snapshot: wait until everyone has reached their side of the map
        self.players.append(players)
        if objectives is not None and len(objectives):
            self.objs.append(objectives)
        if len(boss_events):
            self.boss.append(boss_events.select(pl.col("tick").cast(pl.Int64), "event"))

    def predict(self):
        """Prediction for the newest snapshot, or None until the match state is complete enough."""
        if len(self.players) < 3 or not self.objs:
            return None
        p = pl.concat(self.players, how="diagonal_relaxed")
        o = pl.concat(self.objs, how="diagonal_relaxed")
        mb = pl.concat(self.boss) if self.boss else pl.DataFrame(schema={"tick": pl.Int64, "event": pl.String})
        if not (o["objective_type"] == "patron").any():
            return None
        m = ff.match_from_frames(p, ff.objectives_from_frames(o, mb), False)
        if m is None:
            return None
        m["extra"] = pe.extra_from_frame(p)
        eng = ce.snapshot_engagements(m)
        D, _ = nnp.prep_match(m, eng, self.ck["centers"])
        D = nnp.stack([D])
        n = len(D["full"])
        with torch.no_grad(), torch.autocast(self.dev, dtype=torch.bfloat16, enabled=self.dev == "cuda"):
            for g, Pm, hero, G in nnp.batches(
                D, np.array([n - 1]), 1, self.dev, self.ck["gmean"], self.ck["gstd"], self.ck["hero_map"]
            ):
                z, dd, al, hl = self.net(Pm, hero, G)
        pz = torch.sigmoid(z.float())[0].cpu().numpy()
        pa = float(torch.sigmoid(al.float())[0])
        heat = torch.softmax(hl.float(), -1)[0].cpu().numpy()
        pdie = torch.sigmoid(dd.float())[0].cpu().numpy()
        gi = int(heat.argmax())
        cell = 2 * nnp.EXTENT / nnp.GRID
        gx, gy = gi % nnp.GRID, gi // nnp.GRID
        ids = sorted(p["steam_id"].unique().to_list())
        centers = self.ck["centers"]
        top = np.argsort(-pz)[:3]
        return {
            "game_s": float(m["tick"][-1] / fl.TICK_RATE),
            "tick": int(m["tick"][-1]),
            "p_fight_15s": pa,
            "heat_peak": [float(-nnp.EXTENT + (gx + 0.5) * cell), float(-nnp.EXTENT + (gy + 0.5) * cell)],
            "heat_peak_p": float(heat[gi]),
            "zones": [{"zone": int(k), "x": float(centers[k][0]), "y": float(centers[k][1]), "p": float(pz[k])} for k in top],
            "fight_under_way": bool(D["active"][-1]),
            "die_10s": {str(i): float(pdie[j]) for j, i in enumerate(ids)} if len(pdie) == len(ids) else None,
            "n_snapshots": n,
        }  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--match-id", type=int)
    src.add_argument("--broadcast-url")
    src.add_argument("--replay", help="parsed match directory, played back snapshot by snapshot")
    ap.add_argument("--speed", type=float, default=0.0, help="replay speed (1 = real time, 0 = as fast as possible)")
    ap.add_argument(
        "--every", type=int, default=1, help="predict on every n-th snapshot (catching up on a live stream)"
    )
    ap.add_argument("--out", help="write JSON lines here")
    args = ap.parse_args()

    director = Director(args.model)
    source = ReplaySource(args.replay, args.speed) if args.replay else ApiSource(args.broadcast_url, args.match_id)
    out = open(args.out, "w") if args.out else None  # noqa: SIM115
    t0, k = time.time(), 0
    for tick, players, objectives, boss in source.frames():
        director.add(players, objectives, boss)
        k += 1
        if k % args.every:
            continue
        res = director.predict()
        if res is None:
            continue
        line = json.dumps(res)
        if out:
            out.write(line + "\n")
            out.flush()
        z = res["zones"][0]
        print(
            f"{res['game_s'] / 60:5.1f} min  fight-in-15s {res['p_fight_15s']:.2f}  "
            f"top zone {z['zone']} ({z['p']:.2f})  heat peak ({res['heat_peak'][0]:6.0f},{res['heat_peak'][1]:6.0f})  "
            f"[{time.time() - t0:.0f}s]",
            flush=True,
        )


if __name__ == "__main__":
    main()
