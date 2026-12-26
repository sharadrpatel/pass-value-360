"""Train on four tournaments, test on two later ones:  python download.py && python build.py && python run.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier, early_stopping

from passvalue import evaluate as ev
from passvalue.features import option_features
from passvalue.net import predict, tokens, train
from passvalue.value import ValueModel, expected_value

ROOT = Path(__file__).parent
TEST = ["Euro 2024", "Women's Euro 2025"]
MAX_MISS = 10.0  # yards; beyond this the receiver was probably outside the camera's view
MIN_PASSES = 100
LINE = {"Goalkeeper": "GK", "Back": "DEF", "Midfield": "MID", "Wing": "ATT", "Forward": "ATT", "Striker": "ATT"}


def line_of(position):
    if "Wing Back" in position:
        return "DEF"
    return next(v for k, v in LINE.items() if k in position)


def boosted(X, y, Xv, yv):
    m = LGBMClassifier(n_estimators=1500, learning_rate=0.04, num_leaves=40, min_child_samples=100, subsample=0.8,
                       subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, random_state=0, n_jobs=2, verbose=-1)
    return m.fit(X, y, eval_set=[(Xv, yv)], callbacks=[early_stopping(40, verbose=False)])


def spread(mask, values, fill=0.0):
    out = np.full(mask.shape, fill)
    out[mask] = values
    return out


if __name__ == "__main__":
    torch.set_num_threads(2)
    passes = pd.read_csv(ROOT / "data/processed/passes.csv")
    players = np.load(ROOT / "data/processed/players.npy")
    acc = ev.target_accuracy(passes[~passes.competition.isin(TEST)], players)
    total = len(passes)
    keep = (passes.miss <= MAX_MISS).to_numpy()
    passes, players = passes[keep].reset_index(drop=True), players[keep]
    target, complete = passes.target.to_numpy(), passes.complete.to_numpy()
    row = np.arange(len(passes))

    test = passes.competition.isin(TEST).to_numpy()
    matches = np.sort(passes.match[~test].unique())
    held = np.random.default_rng(0).choice(matches, len(matches) // 10, replace=False)
    val = passes.match.isin(held).to_numpy() & ~test
    fit = ~test & ~val
    print("passes: train", fit.sum(), "validation", val.sum(), "test", test.sum(), flush=True)

    X, mask, names = option_features(passes, players)
    chosen = np.zeros(mask.shape, bool)
    chosen[row, target] = True
    Xt = X[row, target]

    # Baselines: hand-made geometry in boosted trees, and completion from pass length alone.
    g_choose = boosted(X[fit][mask[fit]], chosen[fit][mask[fit]], X[val][mask[val]], chosen[val][mask[val]])
    g_arrive = boosted(Xt[fit], complete[fit], Xt[val], complete[val])
    s = spread(mask[test], g_choose.predict_proba(X[test][mask[test]])[:, 1])
    gbm = s / s.sum(1, keepdims=True), spread(mask[test], g_arrive.predict_proba(X[test][mask[test]])[:, 1])
    length = names.index("distance")
    g_length = boosted(Xt[fit][:, [length]], complete[fit], Xt[val][:, [length]], complete[val])
    near = spread(mask[test], np.exp(-X[test][mask[test]][:, length] / 10))
    simple = near / near.sum(1, keepdims=True), spread(mask[test], g_length.predict_proba(X[test][mask[test]][:, [length]])[:, 1])
    print("trees done", flush=True)

    data = tokens(passes, players)
    net = train(data, target, complete, np.flatnonzero(fit), np.flatnonzero(val), log=lambda s: print(s, flush=True))
    torch.save(net.state_dict(), ROOT / "data/processed/passnet.pt")
    p_net = predict(net, [a[torch.as_tensor(test)] for a in data])
    blend = tuple((a + b) / 2 for a, b in zip(p_net, gbm))

    T, C, M = target[test], complete[test].astype(float), passes.match[test].to_numpy()
    k = np.arange(len(T))
    models = {"length_only": simple, "boosted_trees": gbm, "transformer": p_net, "average": blend}
    res = {"matches": int(passes.match.nunique()), "passes_extracted": total, "passes_used": len(passes),
           "kept_share": {"completed": None, "failed": None}, "test_passes": int(test.sum()),
           "test_matches": int(len(np.unique(M))), "test_completion_rate": round(float(C.mean()), 4),
           "mean_options": round(float(mask[test].sum(1).mean()), 2),
           "intended_target_accuracy": round(acc, 3), "parameters": sum(p.numel() for p in net.parameters()),
           "models": {n: ev.summarise(*p, T, C) for n, p in models.items()}, "transformer_minus_trees": {}}
    raw = pd.read_csv(ROOT / "data/processed/passes.csv", usecols=["miss", "complete"])
    for name, g in (("completed", raw[raw.complete]), ("failed", raw[~raw.complete])):
        res["kept_share"][name] = round(float((g.miss <= MAX_MISS).mean()), 3)
    for part, f in (("choice", lambda p: ev.choice_scores(p[0], T)["log_loss"]),
                    ("choice_top1", lambda p: ev.choice_scores(p[0], T)["top1"]),
                    ("completion", lambda p: ev.completion_scores(p[1][k, T], C)["log_loss"])):
        d = f(p_net) - f(gbm)
        res["transformer_minus_trees"][part] = {"diff": round(float(d.mean()), 4), "ci": ev.match_bootstrap(d, M)}

    # Value of each option, then the quality of the decision against what a typical player would do.
    xg = passes.future_xg.to_numpy()
    value = ValueModel().fit(X, names, (row[fit | val], target[fit | val]), complete[fit | val], xg[fit | val])
    won, lost = value(X[test], mask[test])
    options = expected_value(blend[1], won, lost)
    got = np.where(C == 1, won[k, T], lost[k, T])
    bins = np.array_split(np.argsort(got), 10)
    res["value"] = {"corr_with_future_xg": round(float(np.corrcoef(got, xg[test])[0, 1]), 4),
                    "deciles_predicted": [round(float(got[b].mean()), 4) for b in bins],
                    "deciles_observed": [round(float(xg[test][b].mean()), 4) for b in bins]}
    d = passes[test].reset_index(drop=True)
    d["line"] = d.position.map(line_of)
    d["typical_ev"] = np.nansum(np.where(mask[test], blend[0] * options, 0), 1)
    d["ev"], d["best_ev"] = options[k, T], np.nanmax(options, 1)
    d["p_arrive"], d["p_choose"] = blend[1][k, T], blend[0][k, T]
    d["decision"] = d.ev - d.typical_ev
    d["execution"] = (C - d.p_arrive) * (won[k, T] - lost[k, T])
    d["completion_over_expected"] = C - d.p_arrive
    n = d.groupby("player").x.transform("size")
    q = d[n >= MIN_PASSES]
    centred = lambda c: q[c] - q.groupby("line")[c].transform("mean")
    res["reliability"] = {"players": int(q.player.nunique()), "min_passes": MIN_PASSES,
                          **{c: round(ev.split_half(centred(c), q.player), 2)
                             for c in ("decision", "execution", "completion_over_expected")}}
    table = q.groupby(["player", "team", "competition"]).agg(
        line=("line", lambda s: s.mode()[0]), passes=("x", "size"), completion=("complete", "mean"),
        expected=("p_arrive", "mean"), decision_per_100=("decision", lambda s: 100 * s.mean()),
        execution_per_100=("execution", lambda s: 100 * s.mean())).round(3).sort_values("decision_per_100", ascending=False)
    table.to_csv(ROOT / "results/players.csv")
    (ROOT / "results/metrics.json").write_text(json.dumps(res, indent=2))
    d.to_csv(ROOT / "data/processed/test_scored.csv", index=False)
    np.savez_compressed(ROOT / "data/processed/test_options.npz", players=players[test], choose=blend[0], arrive=blend[1],
                        won=won, lost=lost, ev=options, net_arrive=p_net[1], gbm_arrive=gbm[1])
    print(json.dumps(res, indent=1))
    print(table.head(12).to_string())
