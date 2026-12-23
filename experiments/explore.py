"""Exploratory analyses (notes/exploratory.md), run after the pre-registered ones.

    python experiments/explore.py

Adds the supervised comparators (N-HiTS, PatchTST), a second difficulty definition, failure clustering against
independence within each configuration, and out-of-sample ensemble selection. Writes results/exploratory.json.
"""

import argparse
import itertools
import json

import numpy as np
from scipy.special import ndtr, ndtri, owens_t

from analyze import CLASSICAL, FOUNDATION, RES, Panel, load_usable, summarise
from common import QUANTILES

L = np.array(QUANTILES)
SUPERVISED = ["nhits", "patchtst"]
NAMES = {"FM": "FM", "sup": "supervised", "cl": "classical"}
ORDER = ["FM", "sup", "cl"]


def group_of(m):
    return "FM" if m in FOUNDATION else "sup" if m in SUPERVISED else "cl"


def pair_type(m, n):
    a, b = group_of(m), group_of(n)
    if a == b == "FM":
        return "same-org FM" if FOUNDATION[m] == FOUNDATION[n] else "cross-org FM"
    x, y = sorted([a, b], key=ORDER.index)
    return f"{NAMES[x]}-{NAMES[y]}"


class Stack:
    """Forecasts grouped by horizon so that scores of many items and of ensembles are vectorised."""

    def __init__(self, items, fc, models):
        self.n = len(items)
        self.blocks = []
        for h in sorted({len(it["future"]) for it in items}):
            idx = np.array([i for i, it in enumerate(items) if len(it["future"]) == h])
            y = np.stack([items[i]["future"] for i in idx]).astype(float)
            s = np.array([items[i]["scale"] for i in idx], float)
            q = {m: np.stack([fc[m][i] for i in idx]).astype(float) for m in models}
            self.blocks.append((idx, y, s, q))

    def crps(self, weights):
        """Scaled CRPS per item of the quantile average with the given {model: weight}."""
        out = np.empty(self.n)
        tot = sum(weights.values())
        for idx, y, s, q in self.blocks:
            ens = sum(w * q[m] for m, w in weights.items()) / tot
            d = y[..., None] - ens
            out[idx] = 2 * np.mean(np.maximum(L * d, (L - 1) * d), axis=(1, 2)) / s
        return out


def bvn(h, k, r):
    """P(X <= h, Y <= k) for a standard bivariate normal with correlation r, via Owen's T (h, k nonzero)."""
    sr = np.sqrt(1 - r * r)
    beta = np.where((h * k > 0) | ((h * k == 0) & (h + k >= 0)), 0.0, 0.5)
    tails = owens_t(h, (k - r * h) / (h * sr)) + owens_t(k, (h - r * k) / (k * sr))
    return 0.5 * ndtr(h) + 0.5 * ndtr(k) - tails - beta


def tetrachoric(p1, p2, p11):
    """Correlation of latent normals, thresholded at each model's failure rate, that gives P(both fail) = p11.
    Unlike the lift or the odds ratio, it does not grow just because failures are rare."""
    h = ndtri(np.clip(p1, 1e-6, 1 - 1e-6))
    k = ndtri(np.clip(p2, 1e-6, 1 - 1e-6))
    h, k = np.where(np.abs(h) < 1e-9, 1e-9, h), np.where(np.abs(k) < 1e-9, 1e-9, k)
    lo, hi = np.full(np.shape(h), -0.999), np.full(np.shape(h), 0.999)
    for _ in range(40):  # bisection; P(both fail) increases with the correlation
        mid = (lo + hi) / 2
        below = bvn(h, k, mid) < p11
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return (lo + hi) / 2


def poisson_binomial(p):
    """Distribution of the number of successes of independent Bernoulli(p_j)."""
    dist = np.array([1.0])
    for pj in p:
        dist = np.convolve(dist, [1 - pj, pj])
    return dist


def failure_clustering(fail, fm, configs):
    """Number of foundation models failing per item, observed and if failures were independent within each
    configuration (each model keeping its own failure rate there)."""
    k = np.sum([fail[m] for m in fm], axis=0)
    observed = np.bincount(k, minlength=len(fm) + 1) / len(k)
    expected = np.zeros(len(fm) + 1)
    for c in np.unique(configs):
        mask = configs == c
        p = [fail[m][mask].mean() for m in fm]
        expected += mask.sum() * poisson_binomial(p)
    expected /= len(k)
    var_indep = np.sum((np.arange(len(fm) + 1) - (expected * np.arange(len(fm) + 1)).sum()) ** 2 * expected)
    return {"observed": observed.tolist(), "independent_within_config": expected.tolist(),
            "all_fail_ratio": float(observed[-1] / expected[-1]) if expected[-1] > 0 else None,
            "dispersion_index": float(k.var() / var_indep)}


def greedy(stack, pool, train, test, steps=10):
    """Caruana-style forward selection with replacement on `train` items; scored on `test` items."""
    weights, path = {}, []
    for _ in range(steps):
        best, score = None, np.inf
        for m in pool:
            w = dict(weights)
            w[m] = w.get(m, 0) + 1
            v = stack.crps(w)[train].mean()
            if v < score:
                best, score = m, v
        weights[best] = weights.get(best, 0) + 1
        path.append(best)
    return weights, float(stack.crps(weights)[test].mean())


def main(drop=(), out_name="exploratory.json"):
    items, fc, _, _ = load_usable([m for m in list(FOUNDATION) + CLASSICAL + SUPERVISED if m not in drop])
    n = len(items)
    series = np.array([f"{it['config']}|{it['series']}" for it in items])
    configs = np.array([it["config"] for it in items])
    fm = [m for m in FOUNDATION if m in fc]
    cl = [m for m in CLASSICAL if m in fc]
    sup = [m for m in SUPERVISED if m in fc]
    models = fm + sup + cl
    stack = Stack(items, fc, models)
    crps = np.array([stack.crps({m: 1}) for m in models])
    raw = dict(zip(models, crps, strict=True))
    groups = [g for g in (fm, cl, sup) if g]
    three = Panel(models, crps, *groups)  # each group's mean weighs equally
    pooled = Panel(models, crps, models)  # plain mean over all models
    pairs = list(itertools.combinations(models, 2))
    types = {p: pair_type(*p) for p in pairs}
    ens = {p: stack.crps({p[0]: 1, p[1]: 1}) for p in pairs}
    gain_item = {p: 1 - ens[p] / np.maximum((raw[p[0]] + raw[p[1]]) / 2, 1e-12) for p in pairs}
    diff3 = {p: three.difficulty(p) for p in pairs}
    diffp = {p: pooled.difficulty(p) for p in pairs}
    y = dict(zip(models, three.y, strict=True))

    def corr_with(b, p, w):
        x1, x2 = y[p[0]] - b, y[p[1]] - b
        m1, m2 = np.sum(w * x1) / w.sum(), np.sum(w * x2) / w.sum()
        c1, c2 = x1 - m1, x2 - m2
        return np.sum(w * c1 * c2) / np.sqrt(np.sum(w * c1 * c1) * np.sum(w * c2 * c2))

    kinds = sorted(set(types.values()))
    ref = "FM-supervised" if sup else "FM-classical"

    naive = "seasonal-naive"
    fail = {m: raw[m] > raw[naive] for m in models if m != naive}
    fail_pairs = [p for p in pairs if naive not in p]

    def log_odds(a, b, w):
        """Log odds ratio of failing together; unlike P3's lift it does not depend on the two failure rates."""
        fa, fb = fail[a], fail[b]
        n11, n10 = np.sum(w * (fa & fb)), np.sum(w * (fa & ~fb))
        n01, n00 = np.sum(w * (~fa & fb)), np.sum(w * (~fa & ~fb))
        return float(np.log((n11 + 0.5) * (n00 + 0.5) / ((n10 + 0.5) * (n01 + 0.5))))

    fa = np.array([fail[a] for a, _ in fail_pairs], float)
    fb = np.array([fail[b] for _, b in fail_pairs], float)

    def tetra(w):
        tot = w.sum()
        vals = tetrachoric(fa @ w / tot, fb @ w / tot, (fa * fb) @ w / tot)
        return dict(zip(fail_pairs, vals, strict=True))

    def stats(w):
        out = {}
        sk = three.skill(w)
        metric = {"corr3": {p: corr_with(diff3[p], p, w) for p in pairs},
                  "corr_pooled": {p: corr_with(diffp[p], p, w) for p in pairs},
                  "gain": {p: 1 - np.sum(w * ens[p]) / np.sum(w * (raw[p[0]] + raw[p[1]]) / 2) for p in pairs},
                  # over the better member: does adding the second model help the first? (P4's denominator, the
                  # members' mean, rewards a skill gap even when the worse member adds nothing)
                  "gain_best": {p: 1 - np.sum(w * ens[p]) / min(np.sum(w * raw[p[0]]), np.sum(w * raw[p[1]]))
                                for p in pairs},
                  "cofail_log_odds": {p: log_odds(*p, w) for p in fail_pairs},
                  # added after the first full run, to check the odds ratio against rare-failure inflation
                  "cofail_tetrachoric": tetra(w),
                  # P4's measure item by item, so that a few items with huge scaled CRPS do not decide it
                  "gain_per_item": {p: np.sum(w * gain_item[p]) / w.sum() for p in pairs}}
        for name, vals in metric.items():
            for t in kinds:
                v = [v for p, v in vals.items() if types[p] == t]
                if v:
                    out[f"{name}|{t}"] = float(np.mean(v))
            sign = -1 if name.startswith("gain") else 1  # positive = foundation models more alike than the reference
            out[f"{name}: cross-org FM vs {ref}"] = sign * (out[f"{name}|cross-org FM"] - out[f"{name}|{ref}"])
            # same contrast holding pair skill fixed
            X = [[1, (sk[a] + sk[b]) / 2, abs(sk[a] - sk[b])] + [types[(a, b)] == t for t in kinds if t != ref]
                 for a, b in vals]
            beta = np.linalg.lstsq(np.array(X, float), np.array(list(vals.values())), rcond=None)[0]
            col = 3 + [t for t in kinds if t != ref].index("cross-org FM")
            out[f"{name}: cross-org FM vs {ref}, skill-adjusted"] = float(sign * beta[col])
        return out

    summary = summarise(stats, series)

    clustering = failure_clustering(fail, fm, configs)
    k = np.sum([fail[m] for m in fm], axis=0)
    others = [m for m in models if m not in fm and m != naive]
    best_fm = np.min([raw[m] for m in fm], axis=0)
    best_other = np.min([raw[m] for m in others], axis=0) if others else np.full(n, np.inf)
    rescue = {}
    for lo in (len(fm), len(fm) - 2):
        mask = k >= lo
        share = float(np.mean(best_other[mask] < best_fm[mask])) if mask.any() else None
        winner = [others[j] for j in np.argmin([raw[m][mask] for m in others], axis=0)] if others else []
        rescue[f">={lo} FMs fail"] = {
            "items": int(mask.sum()), "share_another_model_beats_best_FM": share,
            "configs": {str(c): int(v) for c, v in zip(*np.unique(configs[mask], return_counts=True), strict=True)},
            "best other model": {m: winner.count(m) for m in sorted(set(winner))},
            "median ratio best other / best FM": float(np.median(best_other[mask] / best_fm[mask])) if mask.any()
            else None}

    fail_by_config = {str(c): {"all FMs fail": float(np.mean(k[configs == c] == len(fm))),
                               "most FMs fail": float(np.mean(k[configs == c] >= len(fm) - 2)),
                               "mean FM failure rate": float(np.mean([fail[m][configs == c].mean() for m in fm]))}
                      for c in np.unique(configs)}

    # out-of-sample ensemble selection: does a pool beyond foundation models add anything?
    rng = np.random.default_rng(0)
    uniq = np.unique(series)
    selection = {"FM pool": [], "all models": []}
    picks = {m: 0 for m in models}
    for _ in range(20):
        half = set(rng.choice(uniq, len(uniq) // 2, replace=False))
        train = np.array([s in half for s in series])
        test = ~train
        for name, pool in (("FM pool", fm), ("all models", models)):
            wts, score = greedy(stack, pool, train, test)
            selection[name].append(score)
            if name == "all models":
                for m, c in wts.items():
                    picks[m] += c
    best_single = min(fm, key=lambda m: raw[m].mean())
    ensembles = {"best single FM": best_single, "best single FM score": float(raw[best_single].mean()),
                 "greedy FM pool (test)": float(np.mean(selection["FM pool"])),
                 "greedy all models (test)": float(np.mean(selection["all models"])),
                 "greedy improvement from widening the pool": float(np.mean(np.array(selection["FM pool"])
                                                                            - np.array(selection["all models"]))),
                 "picks out of 200, all-model pool": picks,
                 "oracle best FM per item": float(best_fm.mean()),
                 "oracle best of all models per item": float(np.minimum(best_fm, np.min([raw[m] for m in models],
                                                                                        axis=0)).mean())}

    by_config = {}
    for c in np.unique(configs):
        w = (configs == c).astype(float) + 1e-12
        vals = {}
        for p in pairs:
            vals.setdefault(types[p], []).append(corr_with(diff3[p], p, w))
        by_config[str(c)] = {t: float(np.mean(v)) for t, v in vals.items()}

    sk = three.skill(np.ones(n))
    tet = tetra(np.ones(n))
    pair_rows = [{"a": a, "b": b, "type": types[(a, b)], "mean_skill": (sk[a] + sk[b]) / 2,
                  "cofail_tetrachoric": float(tet[(a, b)]) if (a, b) in tet else None,
                  "corr3": float(corr_with(diff3[(a, b)], (a, b), np.ones(n))),
                  "gain": float(1 - ens[(a, b)].mean() / ((raw[a] + raw[b]) / 2).mean()),
                  "gain_best": float(1 - ens[(a, b)].mean() / min(raw[a].mean(), raw[b].mean()))} for a, b in pairs]
    out = {"models": models, "groups": {"FM": fm, "supervised": sup, "classical": cl}, "reference_pair_type": ref,
           "summary": summary, "failure_clustering": clustering, "rescue": rescue, "ensembles": ensembles,
           "failures_by_config": fail_by_config,
           "by_config": by_config, "pairs": pair_rows, "skill": sk,
           "mean_scaled_crps": {m: float(raw[m].mean()) for m in models},
           "failure_rate": {m: float(v.mean()) for m, v in fail.items()}}
    out["dropped"] = list(drop)
    (RES / out_name).write_text(json.dumps(out, indent=1))
    for key, s in summary.items():
        if ":" in key:
            print(f"{key:62s} {s['estimate']:+.3f} [{s['ci'][0]:+.3f}, {s['ci'][1]:+.3f}]")
    print(json.dumps({"failure_clustering": clustering, "rescue": rescue, "ensembles": ensembles}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop", nargs="*", default=[], help="models to leave out (robustness)")
    a = ap.parse_args()
    main(tuple(a.drop), "exploratory.json" if not a.drop else f"exploratory_without_{'_'.join(a.drop)}.json")
