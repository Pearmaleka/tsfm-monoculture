"""The router experiment (notes/router-preregistration.md): can a gate move items away from the default foundation
model, and does it matter whether the fallback is another foundation model?

    python experiments/router.py               # reads results/router_features.npz, writes results/router.json

Runs without the data: the feature file holds only derived numbers.
"""

import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from analyze import RES

FALLBACK_NAMES = {"classical": "AutoCES", "foundation": "TimesFM-3"}
FLOOR = 1e-6
B = 2000
SEEDS = range(1, 11)  # other fold assignments, for the robustness check
GATE = dict(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20, l2_regularization=1.0,
            random_state=0)


def folds(series, k=5, seed=0):
    """Series shuffled, then each assigned to the fold with the fewest items so far."""
    uniq, counts = np.unique(series, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(uniq))
    size, fold_of = np.zeros(k), {}
    for u in order:
        f = int(np.argmin(size))
        fold_of[uniq[u]] = f
        size[f] += counts[u]
    return np.array([fold_of[s] for s in series])


def gate_predictions(X, y, fold):
    pred = np.empty(len(y))
    for f in np.unique(fold):
        test = fold == f
        model = HistGradientBoostingRegressor(**GATE).fit(X[~test], y[~test])
        pred[test] = model.predict(X[test])
    return pred


MARGINS = [0.0, 0.05, 0.1, 0.2, 0.3]


def margin_gate(X, y, c_def, c_fb, series, fold):
    """Post hoc: route only when the predicted log ratio is below -t, with t picked by inner cross-validation on the
    training folds (so the choice never sees the test fold)."""
    route, chosen = np.zeros(len(y), bool), []
    for f in np.unique(fold):
        test = fold == f
        tr = ~test
        pred_in = gate_predictions(X[tr], y[tr], folds(series[tr], seed=1))

        def inner_gain(t, tr=tr, pred_in=pred_in):
            return gains(c_def[tr], np.where(pred_in < -t, c_fb[tr], c_def[tr]), np.ones(tr.sum()))[0]

        t = max(MARGINS, key=inner_gain)
        route[test] = HistGradientBoostingRegressor(**GATE).fit(X[tr], y[tr]).predict(X[test]) < -t
        chosen.append(t)
    return route, chosen


def log_ratio(c_new, c_old):
    return np.log(np.maximum(c_new, FLOOR)) - np.log(np.maximum(c_old, FLOOR))


def gains(c_def, c_route, w):
    """Geometric and arithmetic relative gain of the routed forecasts over the default, with item weights w."""
    geo = 1 - np.exp(np.sum(w * log_ratio(c_route, c_def)) / w.sum())
    arith = 1 - np.sum(w * c_route) / np.sum(w * c_def)
    return geo, arith


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def cluster_weights(series, rng):
    uniq, inv = np.unique(series, return_inverse=True)
    counts = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
    return counts[inv].astype(float)


def interval(f, series, b=B, seed=0):
    rng = np.random.default_rng(seed)
    point = f(np.ones(len(series)))
    reps = np.array([f(cluster_weights(series, rng)) for _ in range(b)])
    lo, hi = np.percentile(reps, [2.5, 97.5], axis=0)
    return point, lo, hi


def main():
    d = np.load(RES / "router_features.npz")
    series, c_def = d["series"], d["crps_default"]
    shared = d["n_fm_fail"] >= 8
    fold = folds(series)
    routes, out = {}, {"n_items": len(series), "n_items_most_FMs_fail": int(shared.sum()),
                       "fallbacks": FALLBACK_NAMES, "gate": GATE}
    for key in FALLBACK_NAMES:
        X, c_fb = d[f"X_{key}"], d[f"crps_{key}"]
        y = np.clip(log_ratio(c_fb, c_def), -5, 5)
        gate_pred = gate_predictions(X, y, fold)
        learned = gate_pred < 0
        rule = np.nan_to_num(X[:, 0], nan=0.0) < 0  # mean backtest log ratio below 0
        margin_route, margins = margin_gate(X, y, c_def, c_fb, series, fold)
        routes[key] = {"learned gate": learned, "backtest rule": rule, "oracle": c_fb < c_def,
                       "learned gate with margin (post hoc)": margin_route}
        res = {}
        for name, r in routes[key].items():
            c_route = np.where(r, c_fb, c_def)
            point, lo, hi = interval(lambda w, c_route=c_route: gains(c_def, c_route, w), series)
            res[name] = {"share routed": float(r.mean()),
                         "geometric gain": [float(point[0]), float(lo[0]), float(hi[0])],
                         "arithmetic gain": [float(point[1]), float(lo[1]), float(hi[1])],
                         "geometric gain, most FMs fail": float(gains(c_def[shared], c_route[shared],
                                                                      np.ones(shared.sum()))[0]),
                         "geometric gain, other items": float(gains(c_def[~shared], c_route[~shared],
                                                                    np.ones((~shared).sum()))[0])}
        for name in ("learned gate", "backtest rule", "learned gate with margin (post hoc)"):
            res[name]["share of oracle gain"] = res[name]["geometric gain"][0] / res["oracle"]["geometric gain"][0]
        res["learned gate with margin (post hoc)"]["margins chosen"] = margins
        # how well the out-of-fold predictions rank the items, and how often a routed item really is better there
        res["diagnostics"] = {"spearman(predicted, actual log ratio)": spearman(gate_pred, y),
                              "spearman(backtest ratio, actual log ratio)": spearman(np.nan_to_num(X[:, 0]), y),
                              "fallback better, all items": float(np.mean(c_fb < c_def)),
                              "fallback better, items the learned gate routes": float(np.mean((c_fb < c_def)[learned])),
                              "fallback better, items the backtest rule routes": float(np.mean((c_fb < c_def)[rule]))}
        res["fallback alone"] = {"geometric gain": float(gains(c_def, c_fb, np.ones(len(c_def)))[0]),
                                 "arithmetic gain": float(gains(c_def, c_fb, np.ones(len(c_def)))[1])}
        out[key] = res

    def contrast(name):
        def f(w):
            a = gains(c_def, np.where(routes["classical"][name], d["crps_classical"], c_def), w)[0]
            b = gains(c_def, np.where(routes["foundation"][name], d["crps_foundation"], c_def), w)[0]
            return np.array([a - b])
        p, lo, hi = interval(f, series)
        return [float(p[0]), float(lo[0]), float(hi[0])]

    out["R1"] = out["classical"]["learned gate"]["geometric gain"]
    out["R2"] = contrast("learned gate")
    out["backtest rule contrast"] = contrast("backtest rule")
    out["margin gate contrast (post hoc)"] = contrast("learned gate with margin (post hoc)")
    out["R1 holds"] = out["R1"][1] > 0
    out["R2 holds"] = out["R2"][1] > 0

    seeds = {}
    for s in SEEDS:
        f = folds(series, seed=s)
        g = {}
        for key in FALLBACK_NAMES:
            X, c_fb = d[f"X_{key}"], d[f"crps_{key}"]
            r = gate_predictions(X, np.clip(log_ratio(c_fb, c_def), -5, 5), f) < 0
            g[key] = float(gains(c_def, np.where(r, c_fb, c_def), np.ones(len(c_def)))[0])
        seeds[s] = g
    out["other fold seeds"] = seeds
    (RES / "router.json").write_text(json.dumps(out, indent=1))

    for key in FALLBACK_NAMES:
        print(f"fallback {FALLBACK_NAMES[key]}")
        for name, r in out[key].items():
            if "geometric gain" in r and isinstance(r["geometric gain"], list):
                g, a = r["geometric gain"], r["arithmetic gain"]
                print(f"  {name:14s} routed {r['share routed']:.2f}  geometric {g[0]:+.4f} [{g[1]:+.4f}, {g[2]:+.4f}]"
                      f"  arithmetic {a[0]:+.4f}  most-FMs-fail {r['geometric gain, most FMs fail']:+.3f}"
                      f"  other {r['geometric gain, other items']:+.4f}")
    print("R1", out["R1"], out["R1 holds"], "| R2", out["R2"], out["R2 holds"])
    print("backtest rule contrast", out["backtest rule contrast"])
    print("other seeds", {k: [round(v[k], 4) for v in seeds.values()] for k in FALLBACK_NAMES})


if __name__ == "__main__":
    main()
