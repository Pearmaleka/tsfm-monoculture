"""Shared by every model environment: needs only numpy and the standard library."""

import json
import os
import pickle
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
OUT = ROOT / "results" / "forecasts"
# the router's backtests reuse the runners: MONO_ITEMS points at another item file, MONO_PREFIX renames the outputs
ITEMS = Path(os.environ.get("MONO_ITEMS", ROOT / "results" / "items.pkl"))
PREFIX = os.environ.get("MONO_PREFIX", "")


def load_items(limit=None):
    with open(ITEMS, "rb") as f:
        items = pickle.load(f)
    return items[:limit] if limit else items


def by_horizon(items):
    groups = {}
    for i, it in enumerate(items):
        groups.setdefault(len(it["future"]), []).append(i)
    return groups


def save(name, items, quantiles, seconds, extra=None):
    """quantiles: list (one per item) of arrays (horizon, 9), monotone, float32."""
    OUT.mkdir(parents=True, exist_ok=True)
    name = PREFIX + name
    q = [np.sort(np.asarray(a, dtype=np.float32), axis=-1) for a in quantiles]
    assert len(q) == len(items) and all(a.shape == (len(it["future"]), 9) for a, it in zip(q, items, strict=True))
    assert all(np.isfinite(a).all() for a in q), name
    np.savez_compressed(OUT / f"{name}.npz", q=np.concatenate(q), lengths=np.array([len(a) for a in q]))
    meta = {"model": name, "seconds": seconds, "n_items": len(items), **(extra or {})}
    (OUT / f"{name}.json").write_text(json.dumps(meta, indent=1))
    print(f"saved {name}: {len(items)} items in {seconds:.0f}s", flush=True)


class Timer:
    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        self.seconds = time.time() - self.t
