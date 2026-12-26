"""Raw StatsBomb JSON -> one row per open-play pass plus a fixed-size array of visible players.

Coordinates are StatsBomb's 120 x 80 yard pitch with the passing team attacking towards x = 120.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MAX_PLAYERS = 22
SET_PIECES = {"Corner", "Free Kick", "Throw-in", "Goal Kick", "Kick Off"}
IGNORED_OUTCOMES = {"Unknown", "Injury Clearance"}
VALUE_WINDOW_S = 15.0


def seconds(event) -> float:
    h, m, s = event["timestamp"].split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def intended_target(start, end, mates, completed) -> tuple[int, float]:
    """Index of the teammate the pass was meant for, and how far off the match is (yards).

    A completed pass went to whoever was nearest its end point. A failed pass is recorded where it was
    cut out, so its end point says little; there we take the teammate closest to the line of the pass,
    looking only beyond the point of interception. evaluate.target_accuracy measures how often that is right.
    """
    if completed:
        d = np.hypot(*(mates - end).T)
    else:
        u = (end - start) / max(np.hypot(*(end - start)), 1e-6)
        rel = mates - start
        along, off = rel @ u, np.abs(rel @ np.array([-u[1], u[0]]))
        short = np.clip(np.hypot(*(end - start)) - 3.0 - along, 0, None)
        # Aim error grows with distance, so judge the miss relative to how far away the teammate is.
        # Prefer the nearer of two teammates on the same line: passes are cut out near their target.
        beyond = np.clip(along - np.hypot(*(end - start)), 0, None)
        d = off / (1 + 0.05 * np.clip(along, 0, None)) + 2.0 * short + 0.2 * beyond + np.where(along <= 0, 50.0, 0.0)
    j = int(np.argmin(d))
    return j, float(d[j])


def future_xg(shots, period, t, team) -> float:
    """Own minus opponent expected goals in the next VALUE_WINDOW_S seconds."""
    return sum(xg if tm == team else -xg for p, s, tm, xg in shots if p == period and t < s <= t + VALUE_WINDOW_S)


def match_passes(events_path: Path, frames_path: Path) -> tuple[list[dict], list[np.ndarray]]:
    events = json.loads(events_path.read_text())
    frames = {f["event_uuid"]: f["freeze_frame"] for f in json.loads(frames_path.read_text())}
    shots = [(e["period"], seconds(e), e["team"]["name"], e["shot"]["statsbomb_xg"])
             for e in events if e["type"]["name"] == "Shot" and e["period"] <= 4]
    rows, players = [], []
    for e in events:
        if e["type"]["name"] != "Pass" or e["id"] not in frames or e["period"] > 4:
            continue
        p = e["pass"]
        outcome = p.get("outcome", {}).get("name", "Complete")
        if p.get("type", {}).get("name") in SET_PIECES or outcome in IGNORED_OUTCOMES:
            continue
        frame = frames[e["id"]]
        mates = [f for f in frame if f["teammate"] and not f["actor"]]
        rivals = [f for f in frame if not f["teammate"]]
        if len(mates) < 2 or len(rivals) < 2 or len(mates) + len(rivals) > MAX_PLAYERS:
            continue
        start, end = np.array(e["location"][:2]), np.array(p["end_location"][:2])
        xy = np.array([m["location"] for m in mates])
        target, miss = intended_target(start, end, xy, outcome == "Complete")
        a = np.full((MAX_PLAYERS, 4), np.nan, dtype=np.float32)  # x, y, teammate, keeper; teammates come first
        for k, f in enumerate(mates + rivals):
            a[k] = (*f["location"], f["teammate"], f["keeper"])
        t = seconds(e)
        rows.append({
            "match": int(events_path.stem), "event": e["id"], "team": e["team"]["name"], "player": e["player"]["name"],
            "position": e["position"]["name"], "period": e["period"], "minute": e["minute"], "second": e["second"],
            "x": start[0], "y": start[1], "end_x": end[0], "end_y": end[1], "complete": outcome == "Complete",
            "pressure": bool(e.get("under_pressure", False)), "high": p["height"]["id"] == 3,
            "header": p.get("body_part", {}).get("name") == "Head",
            "n_mates": len(mates), "target": target, "miss": miss,
            "future_xg": future_xg(shots, e["period"], t, e["team"]["name"])})
        players.append(a)
    return rows, players
