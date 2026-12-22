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


def pair_table(e, groups, org):
    """Residual correlation for every pair of entries, with pair type and the pair's skill."""
    names = [m for g in groups.values() for m in g]
    kind = {m: k for k, g in groups.items() for m in g}
    c = np.corrcoef(e.loc[names].values)
    rows = []
    for i, a in enumerate(names):
        for j in range(i + 1, len(names)):
            b = names[j]
            t = "-".join(sorted([kind[a], kind[b]]))
            if t == "FM-FM":
                t = "FM-FM same org" if org.get(a) == org.get(b) else "FM-FM cross org"
            rows.append((t, c[i, j]))
    return pd.DataFrame(rows, columns=["type", "corr"])


def analyse(y, groups, org, centre):
    fm, stat, deep = groups["FM"], groups["stat"], groups["deep"]
    if centre == "balanced":  # each group's mean weighs a third
        b = (y.loc[fm].mean() + y.loc[stat].mean() + y.loc[deep].mean()) / 3
    else:  # plain mean over all entries; foundation models are 108 of 129
        b = y.loc[fm + stat + deep].mean()
    e = y.sub(b, axis=1)
    e = e.sub(e.mean(axis=1), axis=0)  # remove each entry's overall level
    pairs = pair_table(e, groups, org)
    best = {}
    for m in fm:
        if org[m] not in best or y.loc[m].mean() < y.loc[best[org[m]]].mean():
            best[org[m]] = m
    one = sorted(best.values())
    pr = participation_ratio(e.loc[one].values)
    rng = np.random.default_rng(0)
    null = [participation_ratio(np.array([rng.permutation(r) for r in e.loc[one].values])) for _ in range(1000)]
    # share of each foundation model's residual variance that is the models' common deviation
    common = e.loc[one].mean()
    share = float(common.var() / e.loc[one].var(axis=1).mean())
    return {
        "mean_corr": pairs.groupby("type")["corr"].agg(["mean", "count"]).round(3).to_dict(orient="index"),
        "one_per_org": {"n": len(one), "participation_ratio": round(pr, 2), "null_mean": round(float(np.mean(null)), 2),
                        "null_95": [round(float(np.percentile(null, q)), 2) for q in (2.5, 97.5)]},
        "variance_share_of_common_component": round(share, 3),
    }


def main(results_dir):
    y, meta = load(Path(results_dir))
    kind = {m: meta[m].get("model_type", "?") for m in y.index}
    leak = {m: meta[m].get("testdata_leakage", "?") for m in y.index}
    groups = {
        "FM": [m for m in y.index if kind[m] in ("zero-shot", "pretrained") and leak[m] == "No"],
        "stat": [m for m in y.index if kind[m] == "statistical"],
        "deep": [m for m in y.index if kind[m] == "deep-learning"],
    }
    org = {m: (meta[m].get("org") or m) for m in y.index}
    out = {"n_entries": len(y), "n_configs": y.shape[1], "groups": {k: len(v) for k, v in groups.items()}}
    for centre in ("balanced", "all_entries"):
        out[centre] = analyse(y, groups, org, centre)
    (ROOT / "results" / "leaderboard.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "gift-eval/results")
