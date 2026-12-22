"""Config-level look at the public GIFT-Eval leaderboard (exploratory; seen before the pre-registration).

    git clone --depth 1 --filter=blob:none --sparse https://github.com/SalesforceAIResearch/gift-eval
    (cd gift-eval && git sparse-checkout set results)
    python experiments/pilot_gifteval.py gift-eval/results
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load(results_dir: Path):
    rows, meta = [], {}
    for d in sorted(results_dir.iterdir()):
        p = d / "all_results.csv"
        if not p.exists():
            continue
        try:
            meta[d.name] = json.loads((d / "config.json").read_text())
        except (OSError, json.JSONDecodeError):
            meta[d.name] = {}
        df = pd.read_csv(p)[["dataset", "eval_metrics/mean_weighted_sum_quantile_loss"]]
        df.columns = ["config", "crps"]
        df["model"] = d.name
        rows.append(df)
    p = pd.concat(rows).pivot_table(index="model", columns="config", values="crps")
    return np.log(p.div(p.loc["Seasonal_Naive"], axis=1)), meta


def participation_ratio(e):
    ev = np.clip(np.linalg.eigvalsh(np.corrcoef(e)), 0, None)
    return float(ev.sum() ** 2 / (ev**2).sum())


def main(results_dir):
    y, meta = load(Path(results_dir))
    kind = {m: meta[m].get("model_type", "?") for m in y.index}
    leak = {m: meta[m].get("testdata_leakage", "?") for m in y.index}
    fm = [m for m in y.index if kind[m] in ("zero-shot", "pretrained") and leak[m] == "No"]
    stat = [m for m in y.index if kind[m] == "statistical"]
    deep = [m for m in y.index if kind[m] == "deep-learning"]
    # balanced difficulty: foundation, statistical and deep-learning groups get equal weight
    b = (y.loc[fm].mean() + y.loc[stat].mean() + y.loc[deep].mean()) / 3
    e = y.sub(b, axis=1)
    e = e.sub(e.mean(axis=1), axis=0)
    c = np.corrcoef(e.loc[fm + stat + deep].values)
    idx = {m: i for i, m in enumerate(fm + stat + deep)}

    def mean_corr(a, bb):
        v = [c[idx[i], idx[j]] for i in a for j in bb if i != j]
        return float(np.mean(v))

    org = {m: meta[m].get("org") or m for m in fm}
    best = {}
    for m in fm:
        if org[m] not in best or e.loc[m].mean() < e.loc[best[org[m]]].mean():
            best[org[m]] = m
    one = sorted(best.values())
    pr = participation_ratio(e.loc[one].values)
    rng = np.random.default_rng(0)
    null = [participation_ratio(np.array([rng.permutation(r) for r in e.loc[one].values])) for _ in range(1000)]
    out = {
        "n_entries": len(y),
        "n_configs": y.shape[1],
        "groups": {"foundation_no_leakage": len(fm), "statistical": len(stat), "deep_learning": len(deep)},
        "mean_corr": {"FM-FM": mean_corr(fm, fm), "FM-stat": mean_corr(fm, stat), "FM-deep": mean_corr(fm, deep),
                      "stat-stat": mean_corr(stat, stat), "deep-deep": mean_corr(deep, deep),
                      "stat-deep": mean_corr(stat, deep)},
        "one_per_org": {"n": len(one), "participation_ratio": pr, "null_mean": float(np.mean(null)),
                        "null_95": [float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5))]},
    }
    (ROOT / "results" / "leaderboard.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "gift-eval/results")
