from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .extract import intended_target


def choice_scores(p, target):
    row = np.arange(len(target))
    chosen = p[row, target]
    rank = (p > chosen[:, None]).sum(1)
    return {"log_loss": -np.log(np.clip(chosen, 1e-9, 1)), "top1": (rank == 0).astype(float), "top3": (rank < 3).astype(float)}


def completion_scores(q, y):
    q = np.clip(q, 1e-6, 1 - 1e-6)
    return {"log_loss": -(y * np.log(q) + (1 - y) * np.log(1 - q)), "brier": (q - y) ** 2}


def calibration_error(q, y, bins=20):
    """Mean gap between predicted and observed completion over equal-count bins."""
    idx = np.array_split(np.argsort(q), bins)
    return float(np.mean([abs(q[i].mean() - y[i].mean()) for i in idx]))


def match_bootstrap(diff, match, n=2000, seed=0):
    """95% CI of a mean difference, resampling whole matches."""
    g = pd.Series(diff).groupby(np.asarray(match)).agg(["sum", "count"]).to_numpy()
    k = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    return [round(float(v), 4) for v in np.percentile(g[k, 0].sum(1) / g[k, 1].sum(1), [2.5, 97.5])]


def summarise(p_choose, p_arrive, target, complete):
    row = np.arange(len(target))
    q = p_arrive[row, target]
    out = {"choice_" + k: round(float(v.mean()), 4) for k, v in choice_scores(p_choose, target).items()}
    out |= {"completion_" + k: round(float(v.mean()), 4) for k, v in completion_scores(q, complete).items()}
    out["completion_auc"] = round(float(roc_auc_score(complete, q)), 4)
    out["completion_calibration_error"] = round(calibration_error(q, complete), 4)
    return out


def target_accuracy(passes, players, n=10000, seed=0):
    """Cut completed passes short at a random point and see whether the intended receiver is recovered."""
    d = passes[passes.complete & (passes.miss <= 6)].sample(n, random_state=seed)
    cut = np.random.default_rng(seed).uniform(0.4, 1.0, n)
    hits = 0
    for i, r, f in zip(d.index, d.itertuples(), cut):
        s, e = np.array([r.x, r.y]), np.array([r.end_x, r.end_y])
        hits += intended_target(s, s + f * (e - s), players[i, : r.n_mates, :2].astype(float), False)[0] == r.target
    return hits / n


def split_half(values: pd.Series, player: pd.Series, repeats=200, seed=0):
    """Reliability of a player average: correlation between random halves, Spearman-Brown corrected."""
    rng, rs = np.random.default_rng(seed), []
    v, codes = values.to_numpy(), pd.factorize(player)[0]
    n = codes.max() + 1
    for _ in range(repeats):
        h = rng.random(len(v)) < 0.5
        a, b = (np.bincount(codes[m], v[m], n) / np.maximum(np.bincount(codes[m], minlength=n), 1) for m in (h, ~h))
        c = np.corrcoef(a, b)[0, 1]
        rs.append(2 * c / (1 + c))
    return float(np.mean(rs))
