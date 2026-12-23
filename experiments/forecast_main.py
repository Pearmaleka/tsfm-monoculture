"""Models that run in the main environment: Chronos-Bolt, Chronos-2, Chronos-3, TimesFM-2.5, TimesFM-3, TiRex.

    python experiments/forecast_main.py bolt-small [limit]
"""

import sys

import numpy as np
import torch

from common import QUANTILES, Timer, by_horizon, load_items, save

torch.set_num_threads(2)
BATCH = 64


def chronos(model_id, items):
    from chronos import BaseChronosPipeline

    pipe = BaseChronosPipeline.from_pretrained(model_id, device_map="cpu", dtype=torch.float32)
    out = [None] * len(items)
    for h, idx in by_horizon(items).items():
        for k in range(0, len(idx), BATCH):
            chunk = idx[k : k + BATCH]
            ctx = [torch.tensor(items[i]["context"]) for i in chunk]
            q, _ = pipe.predict_quantiles(ctx, prediction_length=h, quantile_levels=QUANTILES)
            if isinstance(q, list):  # Chronos-2/3: one (variates, h, q) tensor per series
                q = torch.stack([x[0] for x in q])
            for j, i in enumerate(chunk):
                out[i] = q[j].float().numpy()
    return out


def timesfm25(items):
    import timesfm

    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    model.compile(timesfm.ForecastConfig(max_context=2048, max_horizon=64, normalize_inputs=True,
                                         use_continuous_quantile_head=True, force_flip_invariance=True,
                                         infer_is_positive=True, fix_quantile_crossing=True))
    out = [None] * len(items)
    for h, idx in by_horizon(items).items():
        for k in range(0, len(idx), BATCH):
            chunk = idx[k : k + BATCH]
            _, q = model.forecast(horizon=h, inputs=[items[i]["context"].astype(np.float32) for i in chunk])
            for j, i in enumerate(chunk):
                out[i] = q[j, :h, 1:10]  # index 0 is the mean
    return out


def tirex(items, model_id="NX-AI/TiRex"):
    from tirex import load_model

    model = load_model(model_id, device="cpu", backend="torch")
    out = [None] * len(items)
    for h, idx in by_horizon(items).items():
        for k in range(0, len(idx), BATCH):
            chunk = idx[k : k + BATCH]
            q, _ = model.forecast(context=[torch.tensor(items[i]["context"]) for i in chunk], prediction_length=h)
            q = q.numpy() if hasattr(q, "numpy") else np.asarray(q)
            for j, i in enumerate(chunk):
                out[i] = q[j]
    return out


def timesfm3(items):
    import timesfm

    model = timesfm.TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch", device="cpu")
    out = [None] * len(items)
    for h, idx in by_horizon(items).items():
        for k in range(0, len(idx), BATCH):
            chunk = idx[k : k + BATCH]
            res = model.predict_batch([items[i]["context"].astype(np.float32) for i in chunk], horizon=h,
                                      return_quantiles=True)
            for i, r in zip(chunk, res, strict=True):
                out[i] = np.asarray(r.quantiles)[:h]
    return out


MODELS = {
    "chronos-bolt-small": lambda it: chronos("amazon/chronos-bolt-small", it),
    "chronos-2": lambda it: chronos("amazon/chronos-2", it),
    "chronos-3-small": lambda it: chronos("amazon/chronos-3-small", it),
    "timesfm-2.5": timesfm25,
    "tirex": tirex,
    "timesfm-3": timesfm3,
}

if __name__ == "__main__":
    name = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    items = load_items(limit)
    with Timer() as t:
        q = MODELS[name](items)
    save(name if not limit else f"_test_{name}", items, q, t.seconds)
