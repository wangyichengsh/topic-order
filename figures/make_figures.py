"""Redraw the README figures from the numbers in runs/summary.md (copied below).

    python figures/make_figures.py
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).parent
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BLUE, LIGHT, RED, GRAY, DARK = "#1f4e79", "#7aa6d1", "#c0504d", "#888888", "#333333"

# Gap to shuffle with the same setting, paired by seed: (mean, sd over pairs, per-topic min, max)
BLOCKED = {"blocked20": (0.1585, 0.0013, 0.114, 0.224), "blocked1": (0.1633, 0.0207, 0.130, 0.188)}
INTERVENTIONS = [("MoE + QB (baseline)", 0.1633, 0.0207), ("dense model, no router", 0.1933, 0.0426),
                 ("QB bias averaged over 16 steps", 0.1434, 0.0185), ("Adam β1 = 0.98 (was 0.9)", 0.2035, 0.0046)]
MIX_M = np.array([1, 2, 4, 8, 16])
MIX_GAP = np.array([0.1633, 0.0641, 0.0361, 0.0063, -0.0098])
MIX_SD = np.array([0.0207, 0.0020, 0.0168, 0.0093, 0.0077])
# blocked20, by step within a segment: detrended train loss and MaxVio
SEG_LOSS = np.array([.1430, .1278, .1093, .0752, .0584, .0407, .0243, .0092, -.0011, -.0121,
                     -.0231, -.0391, -.0444, -.0489, -.0606, -.0700, -.0774, -.0841, -.0889, -.0958])
SEG_MV = np.array([.464, .311, .239, .200, .183, .167, .155, .154, .141, .132,
                   .130, .125, .122, .120, .119, .116, .116, .114, .112, .111])
SHUFFLE_MV = 0.127


def fig1():
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    labels = {"blocked20": "blocked20\n(20 steps per topic)", "blocked1": "blocked1\n(new topic every step)"}
    for i, (k, (g, _, lo, hi)) in enumerate(BLOCKED.items()):
        ax.barh(i, g, color=BLUE, height=0.5)
        ax.plot([lo, hi], [i, i], color=DARK, lw=1.2)
        for v in (lo, hi):
            ax.plot([v, v], [i - 0.12, i + 0.12], color=DARK, lw=1.2)
        ax.text(hi + 0.006, i, f"+{g:.3f}", va="center")
    ax.set_yticks(range(len(BLOCKED)))
    ax.set_yticklabels([labels[k] for k in BLOCKED])
    ax.set_xlim(0, 0.27)
    ax.set_xlabel("final val loss − shuffle")
    fig.suptitle("Single-topic batches make every topic worse", x=0.02, ha="left", fontsize=10)
    ax.set_title("bar: mean over the 16 topics; whisker: best to worst topic", fontsize=8, color="#555", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_gap_all_topics.png", dpi=170)


def fig2():
    pos = np.arange(len(SEG_LOSS))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7, 2.8))
    a1.plot(pos, SEG_LOSS, "o-", color=BLUE, ms=3)
    a1.axhline(0, color=GRAY, lw=0.8)
    a1.set(xlabel="step within a 20-step topic segment", ylabel="train loss − moving average",
           title="Train loss falls within each segment")
    a2.plot(pos, SEG_MV, "o-", color=RED, ms=3)
    a2.axhline(SHUFFLE_MV, color=GRAY, lw=0.8, ls="--")
    a2.text(19, SHUFFLE_MV + 0.008, "shuffle", ha="right", color=GRAY, fontsize=8)
    a2.set(xlabel="step within a 20-step topic segment", ylabel="MaxVio",
           title="Routing recovers ~6 steps after a switch")
    for a in (a1, a2):
        a.title.set_fontsize(9.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_blocked20_segment.png", dpi=170)


def fig3():
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    y = np.arange(len(INTERVENTIONS))[::-1]
    for yi, (_, g, sd) in zip(y, INTERVENTIONS):
        ax.barh(yi, g, color=BLUE if yi == y[0] else LIGHT, height=0.55)
        ax.errorbar(g, yi, xerr=sd, color=DARK, capsize=3, lw=1)
        ax.text(g + sd + 0.006, yi, f"+{g:.3f}", va="center")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in INTERVENTIONS])
    ax.set_xlim(0, 0.27)
    ax.set_xlabel("blocked1 − shuffle, both with the same setting")
    fig.suptitle("Changing the model or optimizer does not close the gap", x=0.02, ha="left", fontsize=10)
    ax.set_title("error bars: sd over the two seed pairs", fontsize=8, color="#555", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_interventions.png", dpi=170)


def fig4():
    T = 16
    x = (1 / MIX_M - 1 / T) * T / (T - 1)  # between-topic variance left in a step, relative to m = 1
    a = (x * MIX_GAP).sum() / (x * x).sum()
    r2 = 1 - ((MIX_GAP - a * x) ** 2).sum() / ((MIX_GAP - MIX_GAP.mean()) ** 2).sum()
    mm = np.geomspace(1, T, 200)
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.axhline(0, color=GRAY, lw=0.8, ls="--", label="shuffle")
    ax.plot(mm, a * (1 / mm - 1 / T) * T / (T - 1), color=RED, lw=1.4,
            label=f"fit: {a:.3f} · (1/m − 1/16) · 16/15   (R² = {r2:.2f})")
    ax.errorbar(MIX_M, MIX_GAP, yerr=MIX_SD, fmt="o", color=BLUE, capsize=3, ms=5,
                label="measured (± sd over seed pairs)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(MIX_M)
    ax.set_xticklabels(MIX_M)
    ax.minorticks_off()
    ax.set_xlabel("topics per step, m (equal shares; m = 1 is blocked1)")
    ax.set_ylabel("final val loss − shuffle")
    ax.set_title("Mixing topics within each step closes the gap", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_topics_per_step.png", dpi=170)


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4):
        f()
    print(f"wrote figures to {OUT}")
