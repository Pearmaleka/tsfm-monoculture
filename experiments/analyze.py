"""Pre-registered analysis (notes/preregistration.md).

    python experiments/analyze.py
"""

import itertools
import json
from pathlib import Path

import numpy as np

from common import QUANTILES, load_items

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FC = RES / "forecasts"
L = np.array(QUANTILES)
B = 2000

FOUNDATION = {  # model -> organisation
    "chronos-bolt-small": "Amazon",
    "chronos-2": "Amazon",
    "chronos-3-small": "Amazon",
    "timesfm-2.5": "Google",
    "timesfm-3": "Google",
    "tirex": "NXAI",
    "toto": "Datadog",
    "moirai-2": "Salesforce",
    "flowstate": "IBM",
    "sundial": "Tsinghua",
}
CLASSICAL = ["seasonal-naive", "auto-ets", "auto-theta", "auto-ces"]
SAMPLED = ["toto", "sundial"]


def load_forecasts(names, n_items):
    out = {}
    for m in names:
        path = FC / f"{m}.npz"
        if not path.exists():
            continue
        with np.load(path) as z:  # read each array once: z["q"] decompresses the whole array on every access
            q, lengths = z["q"], z["lengths"]
        if len(lengths) != n_items:
            continue
        off = np.r_[0, np.cumsum(lengths)]
        out[m] = [q[off[i] : off[i + 1]] for i in range(n_items)]
    return out


def defined_scale(items):
    """False for items whose context has no seasonal variation: the MASE scale is zero, so scaled CRPS is undefined
    (16 of 1360: 14 covid_deaths, 2 bitbrains series that are all zeros; see notes/deviations.md)."""
    keep = []
    for it in items:
        x, m = it["context"], it["season"]
        d = np.abs(x[m:] - x[:-m]) if len(x) > m else np.abs(np.diff(x))
        keep.append(bool(len(d) and np.mean(d) > 0))
    return np.array(keep)


def load_usable(names):
    """Items with a defined scale and every model's forecasts for them (lists aligned with the items)."""
    items_all = load_items()
    keep = defined_scale(items_all)
    fc_all = load_forecasts(names, len(items_all))
    items = [it for it, k in zip(items_all, keep, strict=True) if k]
    fc = {m: [q for q, k in zip(v, keep, strict=True) if k] for m, v in fc_all.items()}
    return items, fc, items_all, keep


def scaled_crps(q, y, scale):
    d = y[:, None] - q
    return 2 * float(np.mean(np.maximum(L * d, (L - 1) * d))) / scale


def crps_matrix(models, fc, items):
    return np.array([[scaled_crps(fc[m][i], it["future"], it["scale"]) for i, it in enumerate(items)] for m in models])


def wcorr(x, y, w):
    mx, my = np.sum(w * x) / w.sum(), np.sum(w * y) / w.sum()
    cx, cy = x - mx, y - my
    return np.sum(w * cx * cy) / np.sqrt(np.sum(w * cx * cx) * np.sum(w * cy * cy))


class Panel:
    """Log scaled CRPS of every model, and the balanced difficulty estimates of the pre-registration."""

    def __init__(self, models, crps, *groups):
        self.models = list(models)
        self.idx = {m: k for k, m in enumerate(self.models)}
        self.y = np.log(np.maximum(crps, 1e-6))
        self.groups = [[m for m in g if m in self.idx] for g in groups]

    def difficulty(self, exclude=()):
        """Mean over groups of each group's mean log score, leaving out `exclude`; groups weigh equally."""
        means = []
        for g in self.groups:
            rows = [self.idx[m] for m in g if m not in exclude]
            if rows:  # a group emptied by the exclusion drops out (only the two supervised models, exploratory)
                means.append(self.y[rows].mean(0))
        return np.mean(means, axis=0)

    def pair_corr(self, m, n, w):
        b = self.difficulty((m, n))
        return wcorr(self.y[self.idx[m]] - b, self.y[self.idx[n]] - b, w)

    def skill(self, w):
        b = self.difficulty()
        return {m: -float(np.sum(w * (self.y[self.idx[m]] - b)) / w.sum()) for m in self.models}

    def residuals(self, models, w=None):
        b = self.difficulty()
        e = np.array([self.y[self.idx[m]] - b for m in models])
        return e - e.mean(1, keepdims=True)


def pair_type(m, n):
    if m in FOUNDATION and n in FOUNDATION:
        return "same-org FM" if FOUNDATION[m] == FOUNDATION[n] else "cross-org FM"
    if m in FOUNDATION or n in FOUNDATION:
        return "FM-classical"
    return "classical-classical"


def participation_ratio(e):
    ev = np.clip(np.linalg.eigvalsh(np.corrcoef(e)), 0, None)
    return float(ev.sum() ** 2 / (ev**2).sum())


def cluster_weights(series_ids, rng):
    uniq, inv = np.unique(series_ids, return_inverse=True)
    draw = rng.integers(0, len(uniq), len(uniq))
    counts = np.bincount(draw, minlength=len(uniq))
    return counts[inv].astype(float)


def summarise(stat_fn, series_ids, seed=0):
    """Point estimate (all weights 1) and 95% cluster-bootstrap interval of a dict of statistics."""
    rng = np.random.default_rng(seed)
    point = stat_fn(np.ones(len(series_ids)))
    boots = [stat_fn(cluster_weights(series_ids, rng)) for _ in range(B)]
    out = {}
    for k, v in point.items():
        arr = np.array([b[k] for b in boots])
        out[k] = {"estimate": float(v), "ci": [float(np.nanpercentile(arr, 2.5)), float(np.nanpercentile(arr, 97.5))]}
    return out


def main():
    items, fc, items_all, keep = load_usable(list(FOUNDATION) + CLASSICAL)
    n = len(items)
    series = np.array([f"{it['config']}|{it['series']}" for it in items])
    fm = [m for m in FOUNDATION if m in fc]
    cl = [m for m in CLASSICAL if m in fc]
    models = fm + cl
    crps = crps_matrix(models, fc, items)
    panel = Panel(models, crps, fm, cl)
    pairs = list(itertools.combinations(models, 2))
    types = {p: pair_type(*p) for p in pairs}
    fail = {m: crps[models.index(m)] > crps[models.index("seasonal-naive")] for m in models if m != "seasonal-naive"}

    # ensembles: Vincentised average of the two quantile functions
    ens = {}
    for m, k in pairs:
        ens[(m, k)] = np.array(
            [scaled_crps((fc[m][i] + fc[k][i]) / 2, it["future"], it["scale"]) for i, it in enumerate(items)]
        )
    raw = {m: crps[models.index(m)] for m in models}

    def stats(w):
        out = {}
        corr = {p: panel.pair_corr(*p, w) for p in pairs}
        by = {}
        for p, t in types.items():
            by.setdefault(t, []).append(corr[p])
        for t, v in by.items():
            out[f"corr|{t}"] = np.mean(v)
        out["P1 diff"] = out["corr|cross-org FM"] - out["corr|FM-classical"]
        # P2: pair-level regression on skill
        sk = panel.skill(w)
        X, Y = [], []
        for p in pairs:
            a, b = sk[p[0]], sk[p[1]]
            X.append([1, (a + b) / 2, abs(a - b), types[p] == "cross-org FM", types[p] == "same-org FM"])
            Y.append(corr[p])
        beta = np.linalg.lstsq(np.array(X, float), np.array(Y), rcond=None)[0]
        out["P2 cross-org FM coefficient"] = beta[3]
        out["P2 skill coefficient"] = beta[1]
        # P3: co-failure lift
        lifts = {}
        for p in pairs:
            if "seasonal-naive" in p:
                continue
            fa, fb = fail[p[0]], fail[p[1]]
            pa, pb, pab = np.sum(w * fa) / w.sum(), np.sum(w * fb) / w.sum(), np.sum(w * fa * fb) / w.sum()
            lifts.setdefault(types[p], []).append(pab / (pa * pb) if pa > 0 and pb > 0 else np.nan)
        for t, v in lifts.items():
            out[f"lift|{t}"] = np.nanmean(v)
        out["P3 diff"] = out["lift|cross-org FM"] - out["lift|FM-classical"]
        # P4: relative ensemble gain
        gains = {}
        for p in pairs:
            members = np.sum(w * (raw[p[0]] + raw[p[1]]) / 2) / w.sum()
            gains.setdefault(types[p], []).append(1 - (np.sum(w * ens[p]) / w.sum()) / members)
        for t, v in gains.items():
            out[f"gain|{t}"] = np.mean(v)
        out["P4 diff"] = out["gain|FM-classical"] - out["gain|cross-org FM"]
        return out

    summary = summarise(stats, series)
    tests = {
        "P1": bool(summary["P1 diff"]["estimate"] >= 0.10 and summary["P1 diff"]["ci"][0] > 0),
        "P2": bool(summary["P2 cross-org FM coefficient"]["ci"][0] > 0),
        "P3": bool(summary["P3 diff"]["ci"][0] > 0),
        "P4": bool(summary["P4 diff"]["ci"][0] > 0),
    }

    # P5: effective number, one foundation model per organisation, permutation null
    skill = panel.skill(np.ones(n))
    best = {}
    for m in fm:
        o = FOUNDATION[m]
        if o not in best or skill[m] > skill[best[o]]:
            best[o] = m
    one = sorted(best.values())
    e = panel.residuals(one)
    pr = participation_ratio(e)
    rng = np.random.default_rng(0)
    null = [participation_ratio(np.array([rng.permutation(r) for r in e])) for _ in range(1000)]
    tests["P5"] = bool(pr < 0.5 * np.mean(null))
    p5 = {"models": one, "participation_ratio": pr, "null_mean": float(np.mean(null)),
          "null_95": [float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5))],
          "max_possible": len(one)}

    # descriptive: adding a second model to the best foundation model
    order = sorted(fm, key=lambda m: -skill[m])
    top, second = order[0], order[1]
    best_cl = max(cl, key=lambda m: skill[m])

    def mean_ens(a, b):
        key = (a, b) if (a, b) in ens else (b, a)
        return float(ens[key].mean())

    p4_desc = {"best FM": top, "second FM": second, "best classical": best_cl,
               "best FM alone": float(raw[top].mean()), "+ second FM": mean_ens(top, second),
               "+ best classical": mean_ens(top, best_cl)}

    # test-retest reliability of the sampled models
    reliability = {}
    for m in SAMPLED:
        p = FC / f"{m}-seed1.npz"
        if m not in fc or not p.exists():
            continue
        with np.load(p) as z:
            q1, lengths = z["q"], z["lengths"]
        off = np.r_[0, np.cumsum(lengths)]
        pos = {o: k for k, o in enumerate(np.flatnonzero(keep))}  # original index -> index among usable items
        rep = [(j, i) for j, i in enumerate(range(0, len(items_all), 4)) if keep[i]]  # every 4th original item
        c1 = np.array([scaled_crps(q1[off[j] : off[j + 1]], items_all[i]["future"], items_all[i]["scale"])
                       for j, i in rep])
        sub = [pos[i] for _, i in rep]
        b = panel.difficulty()[sub]
        r = np.corrcoef(np.log(np.maximum(c1, 1e-6)) - b, panel.y[panel.idx[m]][sub] - b)[0, 1]
        reliability[m] = float(r)

    corr_matrix = {f"{a}|{b}": float(panel.pair_corr(a, b, np.ones(n))) for a, b in pairs}
    corrected = {}
    for k, v in corr_matrix.items():
        a, b = k.split("|")
        ra, rb = reliability.get(a, 1.0), reliability.get(b, 1.0)
        corrected[k] = v / np.sqrt(ra * rb)

    # exploratory
    all_fail = float(np.mean(np.all([fail[m] for m in fm], axis=0)))
    any_fail = float(np.mean(np.any([fail[m] for m in fm], axis=0)))
    by_config = {}
    for c in sorted({it["config"] for it in items}):
        mask = np.array([it["config"] == c for it in items], float)
        if mask.sum() < 20:
            continue
        v = {}
        for p in pairs:
            v.setdefault(types[p], []).append(panel.pair_corr(*p, mask + 1e-12))
        by_config[c] = {t: float(np.mean(x)) for t, x in v.items()}

    out = {
        "n_items": n,
        "n_items_excluded_undefined_scale": int((~keep).sum()),
        "n_series": int(len(np.unique(series))),
        "models": models,
        "skill": skill,
        "mean_scaled_crps": {m: float(raw[m].mean()) for m in models},
        "summary": summary,
        "tests": tests,
        "P5": p5,
        "P4_descriptive": p4_desc,
        "reliability": reliability,
        "pair_corr": corr_matrix,
        "pair_corr_corrected": corrected,
        "exploratory": {"share_all_FMs_fail": all_fail, "share_any_FM_fails": any_fail,
                        "failure_rate": {m: float(fail[m].mean()) for m in fail}, "by_config": by_config},
    }
    (RES / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"tests": tests, "P5": p5, "reliability": reliability}, indent=1))
    for k in ("corr|cross-org FM", "corr|same-org FM", "corr|FM-classical", "corr|classical-classical",
              "P1 diff", "P2 cross-org FM coefficient", "lift|cross-org FM", "lift|FM-classical", "P3 diff",
              "gain|cross-org FM", "gain|FM-classical", "P4 diff"):
        if k in summary:
            s = summary[k]
            print(f"{k:32s} {s['estimate']:+.3f} [{s['ci'][0]:+.3f}, {s['ci'][1]:+.3f}]")
    print(p4_desc)


if __name__ == "__main__":
    main()
