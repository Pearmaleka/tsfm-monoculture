"""Backtest windows inside each test item's context, for the router (notes/router-preregistration.md).

    python experiments/backtest_items.py        # writes results/backtest_items.pkl
    experiments/run_router.sh                   # forecasts them with the default and the fallbacks
"""

import pickle

import numpy as np

from analyze import defined_scale
from common import ROOT, load_items

K = 3  # windows per item at most


def windows(it, k=K):
    """The last h points of the context, the h before them, ...; each needs max(2m, 2h, 12) points before it."""
    x, h, m = it["context"], len(it["future"]), it["season"]
    need = max(2 * m, 2 * h, 12)
    out = []
    for j in range(1, k + 1):
        end = len(x) - (j - 1) * h
        start = end - h
        if start < need:
            break
        ctx = x[:start]
        d = np.abs(ctx[m:] - ctx[:-m]) if len(ctx) > m else np.abs(np.diff(ctx))
        scale = float(np.mean(d)) if len(d) and np.mean(d) > 0 else float(np.mean(np.abs(ctx)) + 1e-8)
        keep = {key: it[key] for key in ("config", "series", "window", "freq", "season")}
        out.append({**keep, "context": ctx, "future": x[start:end], "scale": scale, "j": j})
    return out


def main():
    items = load_items()
    usable = [it for it, k in zip(items, defined_scale(items), strict=True) if k]
    bt = []
    for p, it in enumerate(usable):
        for w in windows(it):
            w["parent"] = p
            bt.append(w)
    with open(ROOT / "results" / "backtest_items.pkl", "wb") as f:
        pickle.dump(bt, f)
    per_item = np.bincount([w["parent"] for w in bt], minlength=len(usable))
    print(f"{len(bt)} backtest windows for {len(usable)} items; items with 0/1/2/3 windows:",
          np.bincount(per_item, minlength=K + 1).tolist())


if __name__ == "__main__":
    main()
