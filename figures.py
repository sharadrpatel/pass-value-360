"""Draw the README figures (run after run.py)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Arc, Rectangle

ROOT = Path(__file__).parent
OUT = ROOT / "results/figures"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.dpi": 200, "figure.constrained_layout.use": True})


def pitch(ax, x0=55):
    line = dict(ec="#bdbdbd", fc="none", lw=1.2, zorder=1)
    for args in [((0, 0), 120, 80), ((102, 18), 18, 44), ((114, 30), 6, 20), ((120, 36), 1.6, 8), ((0, 18), 18, 44)]:
        ax.add_patch(Rectangle(*args, **line))
    ax.plot([60, 60], [0, 80], color="#bdbdbd", lw=1.2, zorder=1)
    ax.add_patch(Arc((60, 40), 20, 20, color="#bdbdbd", lw=1.2))
    ax.add_patch(Arc((108, 40), 20, 20, theta1=127, theta2=233, color="#bdbdbd", lw=1.2))
    ax.set(xlim=(x0, 122.5), ylim=(82, -2), aspect="equal")
    ax.axis("off")


def example(d, o):
    """A held-out completed pass where the chosen option was worth clearly more than the usual one."""
    n = d.n_mates.to_numpy()
    prob = np.nanmax(np.where(np.arange(22) < n[:, None], o["choose"], np.nan), 1)
    ok = d[(d.x.between(65, 95)) & (d.complete) & (d.end_x > d.x + 10) & (d.end_x > 95) & (n >= 6) & (n <= 8) & (prob < 0.6)
           & (d.p_arrive.between(0.4, 0.8)) & (d.future_xg > 0)]
    i = ok.decision.idxmax()
    r, p = d.loc[i], o["players"][i]
    fig, ax = plt.subplots(figsize=(8, 7.4))
    pitch(ax, 58)
    m, riv = p[:, 2] == 1, p[:, 2] == 0
    ax.plot(p[riv, 0], p[riv, 1], "o", ms=13, color="#a8a8a8", mec="white", mew=1.5, zorder=3)
    ev, arrive, choose = o["ev"][i], o["arrive"][i], o["choose"][i]
    for j in np.flatnonzero(m):
        x, y = p[j, :2]
        picked = j == r.target
        ax.plot([r.x, x], [r.y, y], color=ORANGE if picked else BLUE, lw=1 + 9 * choose[j], alpha=1 if picked else 0.45, zorder=2)
        ax.plot(x, y, "o", ms=15, color=ORANGE if picked else BLUE, mec="white", mew=1.5, zorder=4)
        right = x >= r.x + 1  # labels sit on the far side of the receiver, clear of the pass lines
        chance = ">99%" if arrive[j] > 0.99 else f"{100 * arrive[j]:.0f}%"
        ax.annotate(f"{chance}  {1000 * ev[j]:+.0f}", (x, y), xytext=(13 if right else -13, 0), textcoords="offset points",
                    ha="left" if right else "right", va="center", fontsize=10.5, zorder=6, fontweight="bold" if picked else "normal",
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
    ax.plot(r.x, r.y, "o", ms=17, color=INK, mec="white", mew=1.5, zorder=5)
    ax.set_title(f"{r.player}, {r.competition}, {r.minute}'")
    ax.text(58, 85, "Black: passer. Orange: the pass he played. Grey: opponents. Line width: how likely a typical player\n"
            "is to choose that option. Labels: chance the pass arrives, then its value (xG in 15 s, x1000). Data: StatsBomb.",
            color=MUTED, fontsize=9.5, va="top")
    fig.savefig(OUT / "example.png", bbox_inches="tight")
    print("example:", r.player, r.team, r.competition, r.minute, "decision", round(r.decision, 4))


def calibration(d, o):
    y = d.complete.to_numpy(float)
    k = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    ax.plot([0, 100], [0, 100], color=MUTED, lw=1, ls=(0, (4, 3)))
    for name, key, colour, mark in [("Boosted trees", "gbm_arrive", ORANGE, "s"), ("Transformer", "net_arrive", BLUE, "o")]:
        q = o[key][k, d.target]
        bins = np.array_split(np.argsort(q), 20)
        ax.plot([100 * q[b].mean() for b in bins], [100 * y[b].mean() for b in bins], mark, color=colour, ms=7, mec="white", mew=1, label=name)
    ax.set(xlabel="Predicted chance the pass arrives (%)", ylabel="Passes that arrived (%)", xlim=(0, 100), ylim=(0, 100))
    ax.legend(frameon=False, loc="upper left", labelcolor=INK)
    ax.set_title("Calibration on two unseen tournaments")
    fig.savefig(OUT / "calibration.png")


def value(res):
    v = res["value"]
    x = np.arange(1, 11)
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ax.axhline(0, color="#bdbdbd", lw=1)
    ax.plot(x, [1000 * a for a in v["deciles_predicted"]], "-o", color=MUTED, lw=2, ms=7, mec="white", mew=1, label="Predicted")
    ax.plot(x, [1000 * a for a in v["deciles_observed"]], "-o", color=BLUE, lw=2, ms=7, mec="white", mew=1, label="Observed")
    ax.set(xlabel="Test passes, from least to most valuable tenth", ylabel="Expected goals in next 15 s (x1000)", xticks=x)
    ax.legend(frameon=False, loc="upper left", labelcolor=INK)
    ax.set_title("Passes the model values highly are followed by better chances")
    fig.savefig(OUT / "value.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ROOT / "data/processed/test_scored.csv")
    o = dict(np.load(ROOT / "data/processed/test_options.npz"))
    calibration(d, o)
    value(json.loads((ROOT / "results/metrics.json").read_text()))
    example(d, o)
