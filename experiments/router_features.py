"""Features and test-window scores for the router (notes/router-preregistration.md).

    python experiments/router_features.py      # after run_router.sh; writes results/router_features.npz

The output holds only derived numbers (features, scaled CRPS per item), so `router.py` runs without the data.
"""

import pickle

import numpy as np

from analyze import FOUNDATION, RES, load_forecasts, load_usable, scaled_crps

DEFAULT = "chronos-3-small"
FALLBACKS = {"classical": "auto-ces", "foundation": "timesfm-3"}
FREQ_CODE = {"H": 0, "D": 1, "W": 2, "M": 3, "Q": 4, "A": 5}
SERIES_FEATURES = ["freq", "season", "log_h", "log_len", "zero_share", "cv", "acf", "level_shift",
                   "spectral_entropy"]
FEATURES = ["bt_ratio_mean", "bt_ratio_last", "bt_def_level", "n_bt", "disagree", "width_def", "width_fb",
            *SERIES_FEATURES]


def series_features(it):
    x = np.asarray(it["context"], float)
    h, m, s = len(it["future"]), it["season"], it["scale"]
    lag = max(m, 1)
    seg = x[-1024:]
    acf = np.nan
    if len(seg) > lag + 2 and seg[lag:].std() > 0 and seg[:-lag].std() > 0:
        acf = float(np.corrcoef(seg[lag:], seg[:-lag])[0, 1])
    shift = float((x[-h:].mean() - x[-2 * h : -h].mean()) / s) if len(x) >= 2 * h else np.nan
    p = np.abs(np.fft.rfft(x[-512:] - x[-512:].mean())[1:]) ** 2
    entropy = np.nan
    if len(p) > 1 and p.sum() > 0:
        p = p / p.sum()
        entropy = float(-np.sum(p[p > 0] * np.log(p[p > 0])) / np.log(len(p)))
    return [FREQ_CODE[it["freq"][0]], m, np.log(h), np.log(len(x)), float(np.mean(x == 0)),
            float(x.std() / (np.abs(x).mean() + 1e-8)), acf, shift, entropy]


def backtest_features(items, bt, q_def, q_fb):
    """Per test item: mean and last-window log CRPS ratio (fallback / default), default's error level, count."""
    out = np.full((len(items), 4), np.nan)
    out[:, 3] = 0
    by_parent = {}
    for k, w in enumerate(bt):
        by_parent.setdefault(w["parent"], []).append(k)
    for p, ks in by_parent.items():
        level = np.abs(items[p]["context"]).mean() + 1e-8
        eps = 1e-3 * level
        ratios, levels, last = [], [], np.nan
        for k in ks:
            c_def = scaled_crps(q_def[k], bt[k]["future"], 1.0)
            c_fb = scaled_crps(q_fb[k], bt[k]["future"], 1.0)
            ratios.append(np.log((c_fb + eps) / (c_def + eps)))
            levels.append(np.log((c_def + eps) / level))
            if bt[k]["j"] == 1:
                last = ratios[-1]
        out[p] = [np.mean(ratios), last, np.mean(levels), len(ks)]
    return out


def window_features(it, q_def, q_fb):
    s = it["scale"]
    disagree = np.log1p(np.mean(np.abs(q_fb[:, 4] - q_def[:, 4])) / s)
    width = [np.log1p(np.mean(q[:, 8] - q[:, 0]) / s) for q in (q_def, q_fb)]
    return [disagree, *width]


def main():
    names = list(FOUNDATION) + ["seasonal-naive", "auto-ces"]
    items, fc, _, _ = load_usable(names)
    with open(RES / "backtest_items.pkl", "rb") as f:
        bt = pickle.load(f)
    bt_fc = load_forecasts([f"bt-{m}" for m in [DEFAULT, *FALLBACKS.values()]], len(bt))
    crps = {m: np.array([scaled_crps(fc[m][i], it["future"], it["scale"]) for i, it in enumerate(items)])
            for m in names}
    fm_fail = np.sum([crps[m] > crps["seasonal-naive"] for m in FOUNDATION], axis=0)
    ser = np.array([series_features(it) for it in items])
    out = {"features": np.array(FEATURES), "series": np.array([f"{it['config']}|{it['series']}" for it in items]),
           "config": np.array([it["config"] for it in items]), "n_fm_fail": fm_fail,
           "crps_default": crps[DEFAULT]}
    for key, m in FALLBACKS.items():
        b = backtest_features(items, bt, bt_fc[f"bt-{DEFAULT}"], bt_fc[f"bt-{m}"])
        w = np.array([window_features(it, fc[DEFAULT][i], fc[m][i]) for i, it in enumerate(items)])
        out[f"X_{key}"] = np.column_stack([b, w, ser])
        out[f"crps_{key}"] = crps[m]
    np.savez_compressed(RES / "router_features.npz", **out)
    print(f"{len(items)} items, {len(FEATURES)} features; backtest windows per item:",
          np.bincount(out["X_classical"][:, 3].astype(int)).tolist())


if __name__ == "__main__":
    main()
