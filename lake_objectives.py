"""Destroy times of the lane Guardians (Tier 1 Walkers) from the data lake.

The replay parser does not export Tier 1 Walkers, but Valve's match metadata (in the lake) records the time every
objective was destroyed. Names are matched to the replay's sides and lanes by comparing Tier 2 Walker times:
the lake's Team1 is the side whose patron has y > 0 (the video's white team), and lake lanes 1 / 3 / 4 are replay
lanes 1 / 4 / 6.
"""

import datetime as dt
import json
import os

import duckdb
import polars as pl

LAKE = "ducklake:https://data.deadlock-api.com/v1/catalog.ducklake"
LANE = {"1": 1, "3": 4, "4": 6}


def tier1_times(match_id: int, start_time: dt.datetime, cache_dir: str = "data/lake_objectives"):
    """{(owner_is_white, replay_lane): destroyed second, or None if it never fell}."""
    path = os.path.join(cache_dir, f"{match_id}.json")
    if os.path.exists(path):
        with open(path) as f:
            rows = json.load(f)
    else:
        c = duckdb.connect()
        c.sql("SET memory_limit='4GB'; SET threads=4; SET read_ahead_depth=0;")
        c.sql("INSTALL ducklake; LOAD ducklake; INSTALL httpfs; LOAD httpfs;")
        c.sql(f"ATTACH '{LAKE}' AS dl (READ_ONLY); USE dl;")
        lo = (start_time - dt.timedelta(minutes=1)).isoformat()
        hi = (start_time + dt.timedelta(minutes=2)).isoformat()
        rows = c.sql(
            f"""select "objectives.destroyed_time_s", "objectives.team", "objectives.team_objective"
                from match_player where start_time >= '{lo}' and start_time < '{hi}' and match_id = {match_id} limit 1"""
        ).fetchall()
        rows = [list(r) for r in rows]
        os.makedirs(cache_dir, exist_ok=True)
        with open(path, "w") as f:
            json.dump(rows, f)
    if not rows:
        return {}
    times, teams, names = rows[0]
    out = {}
    for t, team, name in zip(times, teams, names):
        if name.startswith("Tier1Lane"):
            out[(team == "Team1", LANE[name[len("Tier1Lane") :]])] = t if t > 0 else None
    return out


def start_time_of(match_id: int):
    for f in ("data/selected.parquet", "data/selected_2000.parquet"):
        if os.path.exists(f):
            d = pl.read_parquet(f).filter(pl.col("match_id") == match_id)
            if len(d):
                return d["start_time"][0]
    return None
