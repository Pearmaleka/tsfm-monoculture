"""End-to-end run of the analysis, exploratory analysis and figures on synthetic forecasts."""

import json

import numpy as np

import analyze
import explore
import figures


def synthetic(tmp_path):
    rng = np.random.default_rng(0)
    items = []
    for c, h in (("a/H", 6), ("b/D", 4), ("c/M", 3)):
        for s in range(12):
            for w in range(2):
                ctx = rng.normal(10, 2, 40) if s else np.zeros(40)  # series 0 is flat: no defined scale
                items.append({"config": c, "series": str(s), "window": w, "future": rng.normal(10, 2, h),
                              "context": ctx, "season": 4, "scale": 1.0 + rng.random() if s else 1e-8})
    groups = {m: "FM" for m in analyze.FOUNDATION} | {m: "cl" for m in analyze.CLASSICAL}
    groups |= {m: "sup" for m in explore.SUPERVISED}
    shared = {g: [rng.normal(0, 1, len(it["future"])) for it in items] for g in ("FM", "cl", "sup")}
    for m, g in groups.items():
        q = []
        for i, it in enumerate(items):
            centre = it["future"] + shared[g][i] + rng.normal(0, 1, len(it["future"]))
            q.append(centre[:, None] + np.linspace(-1.5, 1.5, 9)[None, :])
        np.savez_compressed(tmp_path / f"{m}.npz", q=np.concatenate(q).astype(np.float32),
                            lengths=np.array([len(a) for a in q]))
    return items


def test_pipeline_runs_end_to_end(tmp_path, monkeypatch):
    items = synthetic(tmp_path)
    monkeypatch.setattr(analyze, "load_items", lambda limit=None: items)
    for mod in (analyze, explore):
        monkeypatch.setattr(mod, "RES", tmp_path)
    monkeypatch.setattr(analyze, "FC", tmp_path)
    monkeypatch.setattr(analyze, "B", 20)
    monkeypatch.setattr(figures, "RES", tmp_path)
    monkeypatch.setattr(figures, "FIG", tmp_path / "fig")
    analyze.main()
    explore.main()
    figures.main()
    s = json.loads((tmp_path / "summary.json").read_text())
    ex = json.loads((tmp_path / "exploratory.json").read_text())
    assert set(s["tests"]) == {"P1", "P2", "P3", "P4", "P5"}
    assert s["n_items_excluded_undefined_scale"] == 6 and s["n_items"] == len(items) - 6
    # the synthetic models share errors within their group, so same-group pairs agree more
    assert s["summary"]["corr|cross-org FM"]["estimate"] > s["summary"]["corr|FM-classical"]["estimate"]
    assert ex["summary"]["corr3: cross-org FM vs FM-supervised"]["estimate"] > 0
    obs = ex["failure_clustering"]["observed"]
    assert np.isclose(sum(obs), 1) and np.isclose(sum(ex["failure_clustering"]["independent_within_config"]), 1)
    assert len(list((tmp_path / "fig").glob("*.png"))) == 4
