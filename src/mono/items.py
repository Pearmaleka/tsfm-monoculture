"""Evaluation items from a GIFT-Eval subset: (series, window) pairs at the end of each series.

Only numpy and pyarrow are needed, so every model environment can load the same items.
"""

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "gifteval"
ITEMS = ROOT / "results" / "items.pkl"

# config -> (path under data/gifteval, horizon, season used for scaling and seasonal naive)
CONFIGS = {
    "electricity/H": ("electricity/H", 48, 24),
    "solar/H": ("solar/H", 48, 24),
    "ett1/H": ("ett1/H", 48, 24),
    "LOOP_SEATTLE/H": ("LOOP_SEATTLE/H", 48, 24),
    "bizitobs_l2c/H": ("bizitobs_l2c/H", 48, 24),
    "jena_weather/H": ("jena_weather/H", 48, 24),
    "kdd_cup_2018/H": ("kdd_cup_2018_with_missing/H", 48, 24),
    "bitbrains_fast_storage/H": ("bitbrains_fast_storage/H", 48, 24),
    "hospital/M": ("hospital", 12, 12),
    "us_births/D": ("us_births/D", 30, 7),
    "restaurant/D": ("restaurant", 30, 7),
    "car_parts/M": ("car_parts_with_missing", 12, 12),
    "m4_monthly/M": ("m4_monthly", 18, 12),
    "m4_weekly/W": ("m4_weekly", 13, 1),
    "covid_deaths/D": ("covid_deaths", 30, 7),
    "saugeenday/D": ("saugeenday/D", 30, 7),
    "hierarchical_sales/D": ("hierarchical_sales/D", 30, 7),
    "m4_quarterly/Q": ("m4_quarterly", 8, 4),
    "m4_yearly/A": ("m4_yearly", 6, 1),
}
MAX_CONTEXT = 2048
TARGET_ITEMS = 80  # per config


@dataclass
class Item:
    config: str
    series: str  # series id, with the variate index for multivariate data
    window: int  # 0 = last window, 1 = the one before, ...
    freq: str
    season: int
    context: np.ndarray  # float32, gaps filled
    future: np.ndarray  # float32, no gaps
    scale: float  # mean absolute seasonal difference of the context (for scaled losses)


def _read(path: Path):
    with pa.memory_map(str(path)) as src:
        try:
            return pa.ipc.open_stream(src).read_all()
        except pa.ArrowInvalid:
            return pa.ipc.open_file(src).read_all()


def _fill(x: np.ndarray) -> np.ndarray:
    """Linear interpolation inside, nearest value at the ends; identical input for every model."""
    x = x.astype(np.float64)
    bad = np.isnan(x)
    if bad.all():
        return np.zeros_like(x, dtype=np.float32)
    if bad.any():
        idx = np.arange(len(x))
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x.astype(np.float32)


def univariate_series(config: str):
    path, _, _ = CONFIGS[config]
    t = _read(DATA / path / "data-00000-of-00001.arrow").to_pydict()
    out = []
    for i, tgt in enumerate(t["target"]):
        sid = str(t["item_id"][i])
        if tgt and isinstance(tgt[0], list):  # multivariate: one univariate series per variate
            for v, row in enumerate(tgt):
                out.append((f"{sid}#{v}", np.asarray(row, dtype=np.float64)))
        else:
            out.append((sid, np.asarray(tgt, dtype=np.float64)))
    return out, str(t["freq"][0])


def build(seed: int = 0) -> list[Item]:
    rng = np.random.default_rng(seed)
    items = []
    for config, (_, h, m) in CONFIGS.items():
        series, freq = univariate_series(config)
        order = rng.permutation(len(series))
        windows = max(2, int(np.ceil(TARGET_ITEMS / len(series))))
        windows = min(windows, 10)
        count = 0
        for j in order:
            if count >= TARGET_ITEMS:
                break
            sid, x = series[j]
            for w in range(windows):
                end = len(x) - w * h
                ctx, fut = x[: end - h], x[end - h : end]
                if len(ctx) < max(3 * m, 2 * h, 24) or np.isnan(fut).any() or np.isnan(ctx[-m:]).all():
                    continue
                ctx = _fill(ctx[-MAX_CONTEXT:])
                d = np.abs(ctx[m:] - ctx[:-m]) if len(ctx) > m else np.abs(np.diff(ctx))
                scale = float(np.mean(d)) if len(d) and np.mean(d) > 0 else float(np.mean(np.abs(ctx)) + 1e-8)
                items.append(Item(config, sid, w, freq, m, ctx, fut.astype(np.float32), scale))
                count += 1
                if count >= TARGET_ITEMS:
                    break
    return items


def download() -> None:
    """The GIFT-Eval test files of the 19 configurations (about 165 MB) into data/gifteval."""
    from huggingface_hub import snapshot_download

    patterns = [f"{path}/*" for path, _, _ in CONFIGS.values()]
    snapshot_download("Salesforce/GiftEval", repo_type="dataset", local_dir=DATA, allow_patterns=patterns)


def save(items: list[Item]) -> None:
    ITEMS.parent.mkdir(exist_ok=True)
    with open(ITEMS, "wb") as f:
        pickle.dump([it.__dict__ for it in items], f, protocol=4)


def load() -> list[Item]:
    with open(ITEMS, "rb") as f:
        return [Item(**d) for d in pickle.load(f)]


if __name__ == "__main__":
    if not all((DATA / path).exists() for path, _, _ in CONFIGS.values()):
        download()
    its = build()
    save(its)
    from collections import Counter

    c = Counter(it.config for it in its)
    print(len(its), "items;", dict(c))
    print("series:", len({(it.config, it.series) for it in its}))
