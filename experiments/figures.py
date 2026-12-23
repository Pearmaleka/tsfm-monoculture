"""Figures from results/exploratory.json and results/summary.json into figures/.

    python experiments/figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#8a63d2", "#6b6a63"]
INK, MUTED, GRID = "#2f2e2b", "#6b6a63", "#e4e3dd"
TYPES = ["same-org FM", "cross-org FM", "FM-supervised", "FM-classical", "supervised-supervised",
         "supervised-classical", "classical-classical"]
DIVERGING = LinearSegmentedColormap.from_list("div", [SERIES[0], "#f0efea", SERIES[1]])


def tidy(ax, title=None, xlabel=None, ylabel=None, grid="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=9, color=INK)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=8)


def pairs(ex):
    """Three views of how alike two models are, one dot per model pair, mean and 95% CI per pair type."""
    rows, summ = ex["pairs"], ex["summary"]
    types = [t for t in TYPES if any(r["type"] == t for r in rows)]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.5), sharey=True)
    y = np.arange(len(types))[::-1]
    panels = (
        (axes[0], "corr3", "Miss on the same items?", "residual correlation of log CRPS"),
        (axes[1], "cofail_tetrachoric", "Fail on the same items?", "co-failure, tetrachoric correlation"),
        (axes[2], "gain_best", "Does averaging beat the better one?", "CRPS saved vs the better member"),
    )
    for ax, key, title, xlabel in panels:
        rng = np.random.default_rng(0)
        for yi, t in zip(y, types, strict=True):
            v = np.array([r[key] for r in rows if r["type"] == t and r.get(key) is not None])
            if len(v):
                ax.scatter(v, yi + rng.uniform(-0.18, 0.18, len(v)), s=9, color=MUTED, alpha=0.45, lw=0)
            s = summ.get(f"{key}|{t}")
            if s:
                ax.plot(s["ci"], [yi, yi], color=SERIES[0], lw=2, solid_capstyle="round")
                ax.plot(s["estimate"], yi, "o", color=SERIES[0], ms=5)
        ax.axvline(0, color=INK, lw=0.8)
        tidy(ax, title, xlabel)
    axes[0].set_yticks(y, types, fontsize=8)
    fig.text(0.01, 0.01, "Dots: model pairs (pairs with seasonal naive have no co-failure). Blue: mean over pairs, "
             "95% cluster-bootstrap interval by series.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "pairs.png", dpi=150)
    plt.close(fig)


def skill(ex):
    """Pair correlation against the pair's mean skill: does agreement only track how good the models are?"""
    rows = ex["pairs"]
    show = ["cross-org FM", "same-org FM", "FM-supervised", "FM-classical"]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    other = [r for r in rows if r["type"] not in show]
    ax.scatter([r["mean_skill"] for r in other], [r["corr3"] for r in other], s=14, color=GRID, lw=0, label="other")
    for k, t in enumerate(show):
        v = [r for r in rows if r["type"] == t]
        if v:
            ax.scatter([r["mean_skill"] for r in v], [r["corr3"] for r in v], s=16, color=SERIES[k], lw=0.6,
                       edgecolor="white", label=t)
    ax.axhline(0, color=INK, lw=0.8)
    tidy(ax, "Agreement against skill, one dot per model pair", "pair's mean skill (higher is better)",
         "residual correlation", grid="both")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "skill.png", dpi=150)
    plt.close(fig)


def failures(ex):
    """How many foundation models fail together, against independence within each configuration."""
    fc = ex["failure_clustering"]
    obs, ind = np.array(fc["observed"]), np.array(fc["independent_within_config"])
    k = np.arange(len(obs))
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    ax.bar(k, obs, width=0.7, color=SERIES[0], label="observed")
    ax.plot(k, ind, "o-", color=SERIES[1], lw=2, ms=5, label="if independent within each dataset")
    ax.set_yscale("log")
    ax.set_xticks(k)
    tidy(ax, "Foundation models worse than seasonal naive on the same item", "number of foundation models failing",
         "share of items (log scale)", grid="y")
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "failures.png", dpi=150)
    plt.close(fig)


def heatmap(ex):
    models = ex["models"]
    idx = {m: i for i, m in enumerate(models)}
    c = np.eye(len(models))
    for r in ex["pairs"]:
        c[idx[r["a"]], idx[r["b"]]] = c[idx[r["b"]], idx[r["a"]]] = r["corr3"]
    lim = np.max(np.abs(c[~np.eye(len(models), dtype=bool)]))
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(np.where(np.eye(len(models), dtype=bool), np.nan, c), cmap=DIVERGING, vmin=-lim, vmax=lim)
    ax.set_xticks(range(len(models)), models, rotation=60, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(models)), models, fontsize=7.5)
    for edge in np.cumsum([len(g) for g in ex["groups"].values()])[:-1]:
        ax.axhline(edge - 0.5, color=INK, lw=0.8)
        ax.axvline(edge - 0.5, color=INK, lw=0.8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_title("Residual correlation of log CRPS (difficulty: three groups weighed equally)", loc="left",
                 fontsize=9, color=INK)
    cb = fig.colorbar(im, ax=ax, shrink=0.75)
    cb.ax.tick_params(labelsize=7, colors=MUTED)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "heatmap.png", dpi=150)
    plt.close(fig)


def router(rt):
    """Out-of-sample gains of routing items away from the default, by fallback; and where they come from."""
    fams = [("classical", "to AutoCES", SERIES[1]), ("foundation", "to TimesFM-3", SERIES[0])]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    rows = [(rule, key, label, color) for rule in ("learned gate", "backtest rule") for key, label, color in fams]
    for yi, (rule, key, _, color) in zip(range(len(rows))[::-1], rows, strict=True):
        g = 100 * np.array(rt[key][rule]["geometric gain"])
        ax.plot(g[1:], [yi, yi], color=color, lw=2, solid_capstyle="round")
        ax.plot(g[0], yi, "o", color=color, ms=6)
    ax.set_yticks(range(len(rows))[::-1], [f"{rule}, {label}" for rule, _, label, _ in rows], fontsize=8)
    ax.axvline(0, color=INK, lw=0.8)
    tidy(ax, "CRPS saved by routing, out of sample", "geometric relative gain over always Chronos-3-small, %")
    ax = axes[1]
    x = np.arange(2)
    for k, (key, label, color) in enumerate(fams):
        r = rt[key]["learned gate"]
        v = 100 * np.array([r["geometric gain, most FMs fail"], r["geometric gain, other items"]])
        ax.bar(x + (k - 0.5) * 0.36, v, width=0.34, color=color, label=f"gate {label}")
    n_shared = rt["n_items_most_FMs_fail"]
    labels = [f"items where at least 8\nfoundation models fail ({n_shared})",
              f"all other items ({rt['n_items'] - n_shared})"]
    ax.set_xticks(x, labels, fontsize=8)
    ax.axhline(0, color=INK, lw=0.8)
    tidy(ax, "Where the learned gate gains", ylabel="geometric relative gain, %", grid="y")
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "router.png", dpi=150)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    ex = json.loads((RES / "exploratory.json").read_text())
    pairs(ex)
    skill(ex)
    failures(ex)
    heatmap(ex)
    if (RES / "router.json").exists():
        router(json.loads((RES / "router.json").read_text()))


if __name__ == "__main__":
    main()
