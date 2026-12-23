"""Items for the rationality pilot (PLAN.md).

    python pilots/rationality/build_items.py prev      # origin T-1: last context point removed
    python pilots/rationality/build_items.py nonews M  # origin T with the point at T replaced by model M's own
                                                        # median forecast from origin T-1 (needs prev-M forecasts)
"""

import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "src")]

import numpy as np  # noqa: E402

from analyze import defined_scale, load_forecasts  # noqa: E402
from common import load_items  # noqa: E402

KEEP = ("config", "series", "window", "freq", "season", "scale")


def usable():
    items = load_items()
    return [it for it, k in zip(items, defined_scale(items), strict=True) if k]


def prev(items):
    """Same horizon, one step earlier: targets T..T+h-1."""
    out = []
    for p, it in enumerate(items):
        x = np.asarray(it["context"])
        fut = np.r_[x[-1:], np.asarray(it["future"])[:-1]]
        out.append({**{k: it[k] for k in KEEP}, "context": x[:-1], "future": fut, "parent": p})
    return out


def nonews(items, model):
    """Context at T-1 plus the model's own median forecast for T, so the new point carries no news."""
    q = load_forecasts([f"prev-{model}"], len(items))[f"prev-{model}"]
    out = []
    for p, it in enumerate(items):
        x = np.asarray(it["context"])
        ctx = np.r_[x[:-1], q[p][0, 4]]
        out.append({**{k: it[k] for k in KEEP}, "context": ctx, "future": np.asarray(it["future"]), "parent": p})
    return out


def main():
    items = usable()
    kind = sys.argv[1]
    if kind == "prev":
        out, name = prev(items), "prev_items.pkl"
    else:
        model = sys.argv[2]
        out, name = nonews(items, model), f"nonews_items_{model}.pkl"
    with open(ROOT / "results" / name, "wb") as f:
        pickle.dump(out, f)
    print(f"{len(out)} items -> results/{name}")


if __name__ == "__main__":
    main()
