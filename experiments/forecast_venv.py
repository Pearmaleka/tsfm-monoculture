"""Models that need their own environment (see experiments/envs.md).

    ~/venvs/toto/bin/python experiments/forecast_venv.py toto [limit] [seed]
"""

import sys

import numpy as np

from common import QUANTILES, Timer, by_horizon, load_items, save

STATS_CONTEXT = 1024  # classical models are fitted on the last 1024 points
FREQ_SECONDS = {"H": 3600, "D": 86400, "W-SUN": 604800, "M": 2629800, "Q-DEC": 7889400, "A-DEC": 31557600}


def toto(items, seed=0, samples=128):
    import torch
    from toto.data.util.dataset import MaskedTimeseries
    from toto.inference.forecaster import TotoForecaster
    from toto.model.toto import Toto

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    model = Toto.from_pretrained("Datadog/Toto-Open-Base-1.0").to("cpu").eval()
    fc = TotoForecaster(model.model)
    out = []
    for it in items:
        x = torch.tensor(it["context"], dtype=torch.float32)[None, :]
        step = FREQ_SECONDS.get(it["freq"], 3600)
        inp = MaskedTimeseries(series=x, padding_mask=torch.ones_like(x, dtype=torch.bool),
                               id_mask=torch.zeros_like(x), timestamp_seconds=torch.zeros_like(x),
                               time_interval_seconds=torch.full((1,), step))
        with torch.no_grad():
            f = fc.forecast(inp, prediction_length=len(it["future"]), num_samples=samples, samples_per_batch=samples)
        out.append(np.quantile(f.samples[0, 0].numpy(), QUANTILES, axis=-1).T)  # samples: (1, 1, h, n)
    return out


def moirai2(items):
    import torch
    from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module

    torch.set_num_threads(2)
    module = Moirai2Module.from_pretrained("Salesforce/moirai-2.0-R-small")
    out = [None] * len(items)
    for h, idx in by_horizon(items).items():
        model = Moirai2Forecast(module=module, prediction_length=h, context_length=2048, target_dim=1,
                                feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0)
        for k in range(0, len(idx), 32):
            chunk = idx[k : k + 32]
            pred = model.predict([items[i]["context"][:, None].astype(np.float32) for i in chunk])
            for j, i in enumerate(chunk):
                q = np.asarray(pred[j])  # (num_quantiles, h)
                levels = list(model.module.quantile_levels) if hasattr(model.module, "quantile_levels") else QUANTILES
                out[i] = np.stack([q[levels.index(lv)] for lv in QUANTILES], axis=-1).reshape(h, 9)
    return out


DAILY_DOMAIN = {"us_births/D": "Healthcare", "restaurant/D": "Sales", "covid_deaths/D": "Healthcare",
                "saugeenday/D": "Nature", "hierarchical_sales/D": "Sales"}


def flowstate(items):
    import torch
    from tsfm_public.models.flowstate import FlowStateForPrediction
    from tsfm_public.models.flowstate.utils.utils import get_fixed_factor

    torch.set_num_threads(2)
    model = FlowStateForPrediction.from_pretrained("ibm-granite/granite-timeseries-flowstate-r1").eval()
    levels = list(model.config.quantiles)
    out = []
    for it in items:
        # GIFT-Eval's domain decides whether daily data get a weekly cycle in FlowState's scale factor
        domain = DAILY_DOMAIN.get(it["config"])
        sf = get_fixed_factor(it["freq"].split("-")[0], domain)
        x = torch.tensor(it["context"], dtype=torch.float32)[None, :, None]
        with torch.no_grad():
            o = model(past_values=x, scale_factor=sf, prediction_length=len(it["future"]), batch_first=True)
        q = o.quantile_outputs if getattr(o, "quantile_outputs", None) is not None else o.prediction_outputs
        q = q.squeeze().numpy()  # (9, h)
        if q.shape[0] != 9:
            q = q.T
        out.append(np.stack([q[levels.index(lv)] for lv in QUANTILES], axis=-1))
    return out


def sundial(items, seed=0, samples=20):  # 20 samples, as in the Sundial paper
    import torch
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_pretrained("thuml/sundial-base-128m", trust_remote_code=True).eval()
    out = []
    for it in items:
        x = torch.tensor(it["context"], dtype=torch.float32)[None, :]
        with torch.no_grad():
            s = model.generate(x, max_new_tokens=len(it["future"]), num_samples=samples)  # (1, samples, h)
        s = s[0].numpy()
        out.append(np.quantile(s, QUANTILES, axis=0).T)
    return out


def stats(items, only=None):
    import pandas as pd
    from statsforecast import StatsForecast
    from statsforecast.models import AutoCES, AutoETS, AutoTheta, SeasonalNaive

    # AutoARIMA is left out: with season 24 it takes about 20 s per series on this machine (notes/deviations.md)
    names = {"SeasonalNaive": "seasonal-naive", "AutoETS": "auto-ets", "AutoTheta": "auto-theta", "CES": "auto-ces"}
    if only:  # each model is fitted on its own, so a subset gives the same forecasts
        names = {k: v for k, v in names.items() if v in only}
    res = {v: [None] * len(items) for v in names.values()}
    groups = {}
    for i, it in enumerate(items):
        groups.setdefault((len(it["future"]), it["season"]), []).append(i)
    for (h, m), idx in groups.items():
        df = pd.concat(pd.DataFrame({"unique_id": str(i), "ds": np.arange(len(items[i]["context"][-STATS_CONTEXT:])),
                                     "y": items[i]["context"][-STATS_CONTEXT:].astype(float)}) for i in idx)
        models = {"SeasonalNaive": SeasonalNaive(season_length=m), "AutoETS": AutoETS(season_length=m),
                  "AutoTheta": AutoTheta(season_length=m), "CES": AutoCES(season_length=m)}
        sf = StatsForecast(models=[models[k] for k in names], freq=1, n_jobs=1,
                           fallback_model=SeasonalNaive(season_length=m))
        fc = sf.forecast(df=df, h=h, level=[20, 40, 60, 80])
        for i in idx:
            g = fc[fc["unique_id"] == str(i)]
            for col, name in names.items():
                lo = [g[f"{col}-lo-{lv}"].to_numpy() for lv in (80, 60, 40, 20)]
                hi = [g[f"{col}-hi-{lv}"].to_numpy() for lv in (20, 40, 60, 80)]
                q = np.stack(lo + [g[col].to_numpy()] + hi, axis=-1)
                res[name][i] = np.nan_to_num(q, nan=float(np.nanmean(items[i]["context"])))
    return res


if __name__ == "__main__":
    name = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "-" else None
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    items = load_items(limit)
    prefix = "_test_" if limit else ""
    stride = 1
    if seed != 0:  # test-retest runs of the sampled models: every 4th item
        stride = 4
        items = items[::stride]
    with Timer() as t:
        if name == "stats":
            out = stats(items)
        elif name == "auto-ces":  # the router's backtests need only this one
            out = stats(items, only=["auto-ces"])
        elif name in ("toto", "sundial"):
            out = {name if seed == 0 else f"{name}-seed{seed}": globals()[name](items, seed=seed)}
        else:
            out = {name.replace("moirai2", "moirai-2"): globals()[name](items)}
    for k, q in out.items():
        save(prefix + k, items, q, t.seconds / len(out), {"seed": seed, "stride": stride})
