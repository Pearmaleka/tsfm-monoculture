"""Supervised comparators (exploratory, notes/exploratory.md): N-HiTS and PatchTST trained per configuration on
the data before each series' earliest evaluation window. They share no pretraining data with anything.

    ~/venvs/deep/bin/python experiments/forecast_supervised.py
"""

import logging
import os
import sys

import numpy as np
import pandas as pd

from common import QUANTILES, Timer, load_items, save

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
logging.getLogger("lightning").setLevel(logging.ERROR)


def run(items, which):
    import torch
    from neuralforecast import NeuralForecast
    from neuralforecast.losses.pytorch import MQLoss
    from neuralforecast.models import NHITS, PatchTST

    torch.set_num_threads(2)
    out = [None] * len(items)
    configs = sorted({it["config"] for it in items})
    for c in configs:
        idx = [i for i, it in enumerate(items) if it["config"] == c]
        h = len(items[idx[0]]["future"])
        # training data: each series' context before its earliest window (largest window index)
        earliest = {}
        for i in idx:
            s = items[i]["series"]
            if s not in earliest or items[i]["window"] > items[earliest[s]]["window"]:
                earliest[s] = i
        train = pd.concat(pd.DataFrame({"unique_id": s, "ds": np.arange(len(items[i]["context"])),
                                        "y": items[i]["context"].astype(float)}) for s, i in earliest.items())
        shortest = min(len(items[i]["context"]) for i in idx)
        inp = int(max(2 * h, min(5 * h, shortest - h - 1, 512)))
        common = dict(h=h, input_size=inp, loss=MQLoss(quantiles=QUANTILES), max_steps=300, scaler_type="robust",
                      enable_progress_bar=False, enable_model_summary=False, logger=False, accelerator="cpu",
                      random_seed=0, start_padding_enabled=True, windows_batch_size=256,
                      num_lr_decays=3)
        model = NHITS(**common) if which == "nhits" else PatchTST(**common)
        nf = NeuralForecast(models=[model], freq=1)
        nf.fit(df=train)
        ctx = pd.concat(pd.DataFrame({"unique_id": str(i), "ds": np.arange(len(items[i]["context"])),
                                      "y": items[i]["context"].astype(float)}) for i in idx)
        fc = nf.predict(df=ctx)
        cols = [col for col in fc.columns if col not in ("unique_id", "ds")]
        qcols = sorted([col for col in cols if "ql" in col or "-lo-" in col or "-hi-" in col or "median" in col],
                       key=lambda x: x)
        for i in idx:
            g = fc[fc["unique_id"].astype(str) == str(i)]
            q = np.stack([g[_col(cols, model, lv)].to_numpy() for lv in QUANTILES], axis=-1)
            out[i] = q[:h]
        print(c, which, "input", inp, "columns", len(qcols), flush=True)
    return out


def _col(cols, model, level):
    name = type(model).__name__
    for cand in (f"{name}_ql{level}", f"{name}-ql{level}", f"{name}_ql{level:.1f}"):
        if cand in cols:
            return cand
    if level == 0.5 and f"{name}-median" in cols:
        return f"{name}-median"
    width = round(abs(1 - 2 * level) * 100)
    side = "lo" if level < 0.5 else "hi"
    cand = f"{name}-{side}-{width}"
    if cand in cols:
        return cand
    raise KeyError((level, cols))


if __name__ == "__main__":
    which = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    items = load_items()
    if limit:  # smoke test: one configuration (the first, or the one named)
        cfg = sys.argv[3] if len(sys.argv) > 3 else items[0]["config"]
        items = [it for it in items if it["config"] == cfg][:limit]
    with Timer() as t:
        q = run(items, which)
    if not limit:
        save(which, items, q, t.seconds)
    else:
        print("ok", which, t.seconds, q[0].shape, np.round(q[0][:2], 1))
