import json

import numpy as np

import router


def test_folds_keep_each_series_together_and_balance_items():
    rng = np.random.default_rng(0)
    series = np.repeat([f"s{k}" for k in range(60)], rng.integers(1, 6, 60))
    fold = router.folds(series, k=5, seed=3)
    for s in np.unique(series):
        assert len(set(fold[series == s])) == 1
    sizes = np.bincount(fold)
    assert sizes.max() - sizes.min() <= 5


def test_gains_are_zero_without_routing_and_match_a_known_case():
    c_def = np.array([1.0, 2.0, 4.0])
    assert np.allclose(router.gains(c_def, c_def, np.ones(3)), 0)
    geo, arith = router.gains(c_def, np.array([0.5, 2.0, 4.0]), np.ones(3))
    assert np.isclose(geo, 1 - 0.5 ** (1 / 3)) and np.isclose(arith, 1 - 6.5 / 7)


def test_router_end_to_end_finds_a_learnable_signal(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    n = 600
    series = np.repeat([f"s{k}" for k in range(n // 2)], 2)
    flag = rng.random(n) < 0.3  # the fallback is much better exactly when the first feature says so
    c_def = np.exp(rng.normal(0, 0.3, n))
    out = {"series": series, "config": np.array(["a"] * n), "n_fm_fail": rng.integers(0, 11, n),
           "crps_default": c_def, "features": np.array(["f"] * 3)}
    for key in ("classical", "foundation"):
        X = np.column_stack([np.where(flag, -1.0, 1.0) + rng.normal(0, 0.1, n), rng.normal(size=(n, 2))])
        out[f"X_{key}"] = X
        out[f"crps_{key}"] = c_def * np.where(flag, 0.5, 1.5) * np.exp(rng.normal(0, 0.05, n))
    np.savez(tmp_path / "router_features.npz", **out)
    monkeypatch.setattr(router, "RES", tmp_path)
    monkeypatch.setattr(router, "B", 50)
    monkeypatch.setattr(router, "SEEDS", range(1, 2))
    monkeypatch.setattr(router, "GATE", {**router.GATE, "max_iter": 50})
    router.main()
    res = json.loads((tmp_path / "router.json").read_text())
    assert res["classical"]["learned gate"]["geometric gain"][0] > 0.15
    assert abs(res["classical"]["learned gate"]["share routed"] - flag.mean()) < 0.05
