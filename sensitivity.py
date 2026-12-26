"""Could the rule that guesses who a failed pass was meant for be inflating the completion score?

If failed passes were often assigned odd receivers, the model could learn "odd receiver = failed".
Each check below removes one way that could happen. Run after run.py.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from passvalue.extract import intended_target

ROOT = Path(__file__).parent

if __name__ == "__main__":
    d = pd.read_csv(ROOT / "data/processed/test_scored.csv")
    o = np.load(ROOT / "data/processed/test_options.npz")
    q, players, ok = o["net_arrive"], o["players"], d.complete.to_numpy()
    k = np.arange(len(d))
    p = q[k, d.target]

    def auc(m, score=p):
        return round(float(roc_auc_score(ok[m], score[m])), 3)

    # Label completed passes with the rule used for failed ones: cut them short, then trace the line.
    same, cut = d.target.to_numpy().copy(), np.random.default_rng(0).uniform(0.4, 1.0, len(d))
    for i, r in enumerate(d.itertuples()):
        if r.complete:
            s, e = np.array([r.x, r.y]), np.array([r.end_x, r.end_y])
            same[i] = intended_target(s, s + cut[i] * (e - s), players[i, : r.n_mates, :2].astype(float), False)[0]
    everything = np.ones(len(d), bool)
    res = {"all test passes": auc(everything),
           "failed passes within 1 yard of a teammate's line": auc(ok | (d.miss <= 1).to_numpy()),
           "failed passes within 2 yards": auc(ok | (d.miss <= 2).to_numpy()),
           "only options a typical player picks at least 5% of the time": auc(d.p_choose.to_numpy() >= 0.05),
           "same labelling rule for completed and failed passes": auc(everything, q[k, same])}
    (ROOT / "results/sensitivity.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
