"""Raw JSON -> data/processed/{passes.csv, players.npy}"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from download import COMPETITIONS
from passvalue.extract import match_passes

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"


def one(job):
    label, i = job
    rows, players = match_passes(RAW / f"events/{i}.json", RAW / f"three-sixty/{i}.json")
    return [{**r, "competition": label} for r in rows], players


if __name__ == "__main__":
    jobs = []
    for (c, s), label in COMPETITIONS.items():
        ids = [m["match_id"] for m in json.loads((RAW / f"matches/{c}/{s}.json").read_text())]
        jobs += [(label, i) for i in ids if (RAW / f"three-sixty/{i}.json").exists() and (RAW / f"events/{i}.json").exists()]
    with ProcessPoolExecutor(2) as pool:
        parts = list(pool.map(one, jobs, chunksize=4))
    passes = pd.DataFrame([r for rows, _ in parts for r in rows])
    players = np.stack([a for _, p in parts for a in p])
    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    passes.to_csv(out / "passes.csv", index=False)
    np.save(out / "players.npy", players)
    print(len(jobs), "matches,", len(passes), "passes,", players.shape)
