"""Pick situations for the web page: random draws from the test tournaments under fixed rules, not hand-picked."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
N = 24


def tidy(team):
    return team.replace(" Women's", "").replace("WNT ", "")


if __name__ == "__main__":
    d = pd.read_csv(ROOT / "data/processed/test_scored.csv")
    o = np.load(ROOT / "data/processed/test_options.npz")
    ev, players = o["ev"], o["players"]
    rivals = (players[..., 2] == 0).sum(1)
    spread = np.nanmax(ev, 1) - np.nanmedian(ev, 1)
    ok = d[d.x.between(58, 100) & d.n_mates.between(5, 9) & (rivals >= 6) & (d.miss <= 4) & (spread > 0.008)
           & (np.nanmin(np.where(players[..., 2] == 1, players[..., 0], np.nan), 1) > 42)]
    # One situation per match, half from each tournament.
    pick = pd.concat([g.groupby("match").sample(1, random_state=7).sample(N // 2, random_state=7)
                      for _, g in ok.groupby("competition")]).sample(frac=1, random_state=3)
    info = {}
    for f in (ROOT / "data/raw/matches").rglob("*.json"):
        for m in json.loads(f.read_text()):
            info[m["match_id"]] = (m["home_team"]["home_team_name"], m["away_team"]["away_team_name"], m["competition_stage"]["name"])
    out = []
    for i, r in pick.iterrows():
        home, away, stage = info[r.match]
        n, p = int(r.n_mates), players[i]
        out.append({
            "who": " ".join(r.player.split()), "team": tidy(r.team), "vs": tidy(away if r.team == home else home),
            "cup": r.competition, "stage": stage, "min": int(r.minute) + 1, "ball": [round(r.x, 1), round(r.y, 1)],
            "pick": int(r.target), "ok": bool(r.complete), "typical": round(1000 * r.typical_ev, 1),
            "opts": [[round(float(p[j, 0]), 1), round(float(p[j, 1]), 1), round(float(o["choose"][i, j]), 3),
                      round(float(o["arrive"][i, j]), 3), round(1000 * float(ev[i, j]), 1)] for j in range(n)],
            "foes": [[round(float(q[0]), 1), round(float(q[1]), 1), int(q[3])] for q in p[n:] if not np.isnan(q[0])]})
    (Path(__file__).parent / "situations.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    best = np.mean([np.argmax([q[4] for q in s["opts"]]) == s["pick"] for s in out])
    print(len(ok), "eligible;", len(out), "chosen; player took the top-valued option in", round(best, 2), "completed", np.mean([s["ok"] for s in out]))
    for s in out:
        print(s["who"], "|", s["team"], "v", s["vs"], s["cup"], s["stage"], s["min"], [q[4] for q in s["opts"]], s["pick"], s["ok"])
