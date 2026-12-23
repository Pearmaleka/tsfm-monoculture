"""Analysis of the rationality pilot (PLAN.md): Coibion-Gorodnichenko betas, no-news revisions, corrected forecasts.

    python pilots/rationality/analyze.py        # writes results/rationality_pilot.json
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "src")]

import numpy as np  # noqa: E402

from analyze import RES, load_forecasts, load_usable  # noqa: E402
from common import QUANTILES  # noqa: E402

MODELS = ["chronos-bolt-small", "moirai-2", "tirex", "timesfm-3", "chronos-2", "flowstate", "chronos-3-small"]
BANDS = {"1": (1, 1), "2-4": (2, 4), "5-12": (5, 12), "13+": (13, 10**6)}
L = np.array(QUANTILES)
B = 2000


def band_of(k):
    return next(name for name, (lo, hi) in BANDS.items() if lo <= k <= hi)


def crps(q, y, s):
    d = y[:, None] - q
    return 2 * np.mean(np.maximum(L * d, (L - 1) * d)) / s


def panel(items, q_t, q_prev, q_none):
    """One row per item and target T+k, k = 1..h-1: scaled error, revision, no-news revision, band, item index."""
    rows = []
    for i, it in enumerate(items):
        h, s, y = len(it["future"]), it["scale"], np.asarray(it["future"], float)
        for k in range(1, h):
            f_t, f_prev = q_t[i][k - 1, 4], q_prev[i][k, 4]
            none = (q_none[i][k - 1, 4] - f_prev) / s if q_none is not None else np.nan
            rows.append((i, k, (y[k - 1] - f_t) / s, (f_t - f_prev) / s, none))
    r = np.array(rows)
    return {"item": r[:, 0].astype(int), "k": r[:, 1].astype(int), "err": r[:, 2], "rev": r[:, 3], "none": r[:, 4]}


def ols_beta(x, y, w):
    sw = w.sum()
    mx, my = np.sum(w * x) / sw, np.sum(w * y) / sw
    return np.sum(w * (x - mx) * (y - my)) / np.sum(w * (x - mx) ** 2)


def cluster_draws(series, b, seed=0):
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(series, return_inverse=True)
    for _ in range(b):
        counts = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        yield counts[inv].astype(float)


def corrected_gain(items, q_t, q_prev, p, configs, winsor=None):
    """Leave one configuration out: beta per band from the other configurations, applied to this one's items as a
    shift of every quantile by beta * revision. Geometric relative CRPS change on targets k = 1..h-1."""
    bands = np.array([band_of(k) for k in p["k"]])
    item_cfg = configs[p["item"]]
    x, y = p["rev"], p["err"]
    if winsor:
        x, y = np.clip(x, *np.percentile(x, winsor)), np.clip(y, *np.percentile(y, winsor))
    logs = []
    for c in np.unique(configs):
        beta = {}
        for b in BANDS:
            m = (item_cfg != c) & (bands == b)
            beta[b] = ols_beta(x[m], y[m], np.ones(m.sum())) if m.sum() > 10 else 0.0
        for i in np.flatnonzero(configs == c):
            it = items[i]
            h, s, fut = len(it["future"]), it["scale"], np.asarray(it["future"], float)
            if h < 2:
                continue
            base = q_t[i][: h - 1]
            rev = q_t[i][: h - 1, 4] - q_prev[i][1:h, 4]
            shift = np.array([beta[band_of(k)] for k in range(1, h)]) * rev
            new = base + shift[:, None]
            c0, c1 = crps(base, fut[: h - 1], s), crps(new, fut[: h - 1], s)
            logs.append(np.log(max(c1, 1e-6)) - np.log(max(c0, 1e-6)))
    return float(1 - np.exp(np.mean(logs)))


def main():
    have = [m for m in MODELS if (RES / "forecasts" / f"prev-{m}.npz").exists()]
    items, fc, _, _ = load_usable(have)
    n = len(items)
    series = np.array([f"{it['config']}|{it['series']}" for it in items])
    configs = np.array([it["config"] for it in items])
    prev = load_forecasts([f"prev-{m}" for m in have], n)
    none_names = [m for m in have if (RES / "forecasts" / f"nonews-{m}.npz").exists()]
    none = load_forecasts([f"nonews-{m}" for m in none_names], n)
    out = {"models": have, "no_news_models": none_names, "bands": list(BANDS)}
    for m in have:
        p = panel(items, fc[m], prev[f"prev-{m}"], none.get(f"nonews-{m}"))
        bands = np.array([band_of(k) for k in p["k"]])
        ser = series[p["item"]]
        res = {}
        for b in BANDS:
            sel = bands == b
            x, y, s = p["rev"][sel], p["err"][sel], ser[sel]
            point = ols_beta(x, y, np.ones(sel.sum()))
            draws = np.array([ols_beta(x, y, w) for w in cluster_draws(s, B)])
            lo, hi = np.percentile(draws, [2.5, 97.5])
            px, py = np.percentile(x, [1, 99]), np.percentile(y, [1, 99])
            wins = ols_beta(np.clip(x, *px), np.clip(y, *py), np.ones(sel.sum()))
            res[b] = {"beta": float(point), "ci": [float(lo), float(hi)], "beta_winsorized_1_99": float(wins),
                      "n_targets": int(sel.sum())}
        out[m] = {"cg": res, "correction_gain": corrected_gain(items, fc[m], prev[f"prev-{m}"], p, configs),
                  "correction_gain_winsorized": corrected_gain(items, fc[m], prev[f"prev-{m}"], p, configs,
                                                               winsor=(1, 99))}
        if f"nonews-{m}" in none:
            ratio = []
            for i in range(n):
                sel = p["item"] == i
                denom = np.mean(np.abs(p["rev"][sel]))
                if denom > 0:
                    ratio.append(np.mean(np.abs(p["none"][sel])) / denom)
            out[m]["noise_share_median"] = float(np.median(ratio))
            out[m]["noise_share_pooled"] = float(np.sum(np.abs(p["none"])) / np.sum(np.abs(p["rev"])))
    # go / no-go (PLAN.md)
    best = 0
    for b in BANDS:
        for sign in (1, -1):
            cnt = sum(1 for m in have if sign * out[m]["cg"][b]["beta"] >= 0.1
                      and (out[m]["cg"][b]["ci"][0] > 0 if sign > 0 else out[m]["cg"][b]["ci"][1] < 0))
            best = max(best, cnt)
    gains = sum(1 for m in have if out[m]["correction_gain"] >= 0.01)
    out["criterion_1_models"], out["criterion_2_models"] = best, gains
    out["go"] = best >= 4 and gains >= 4 and len(have) == len(MODELS)
    (RES / "rationality_pilot.json").write_text(json.dumps(out, indent=1))
    for m in have:
        cg = out[m]["cg"]
        line = "  ".join(f"{b}: {cg[b]['beta']:+.3f} [{cg[b]['ci'][0]:+.3f},{cg[b]['ci'][1]:+.3f}]" for b in BANDS)
        extra = f"  noise {out[m]['noise_share_median']:.2f}" if "noise_share_median" in out[m] else ""
        g, gw = out[m]["correction_gain"], out[m]["correction_gain_winsorized"]
        print(f"{m:20s} {line}  gain {g:+.4f} (winsorized {gw:+.4f}){extra}")
    print("criterion 1:", best, "models; criterion 2:", gains, "models; go:", out["go"])


if __name__ == "__main__":
    main()
