import numpy as np

from analyze import Panel, participation_ratio, scaled_crps, wcorr
from common import QUANTILES


def test_scaled_crps_is_zero_for_a_point_mass_on_the_truth_and_grows_with_error():
    y = np.array([1.0, 2.0, 3.0])
    q = np.repeat(y[:, None], len(QUANTILES), axis=1)
    assert scaled_crps(q, y, 1.0) == 0
    assert scaled_crps(q + 1, y, 1.0) > scaled_crps(q + 0.5, y, 1.0) > 0
    assert np.isclose(scaled_crps(q + 1, y, 2.0), scaled_crps(q + 1, y, 1.0) / 2)


def test_weighted_correlation_matches_numpy_and_repeats():
    rng = np.random.default_rng(0)
    x, z = rng.normal(size=50), rng.normal(size=50)
    assert np.isclose(wcorr(x, z, np.ones(50)), np.corrcoef(x, z)[0, 1])
    w = rng.integers(0, 3, 50).astype(float)
    xr, zr = np.repeat(x, w.astype(int)), np.repeat(z, w.astype(int))
    assert np.isclose(wcorr(x, z, w), np.corrcoef(xr, zr)[0, 1])


def test_participation_ratio_bounds():
    rng = np.random.default_rng(0)
    common = rng.normal(size=500)
    same = np.array([common + 1e-3 * rng.normal(size=500) for _ in range(5)])
    indep = rng.normal(size=(5, 500))
    assert participation_ratio(same) < 1.1
    assert 4.5 < participation_ratio(indep) <= 5


def test_difficulty_leaves_the_pair_out_and_weighs_groups_equally():
    models = ["a", "b", "c", "x", "y"]
    crps = np.exp(np.array([[1.0, 2], [3, 4], [5, 6], [10, 10], [20, 20]]))
    p = Panel(models, crps, ["a", "b", "c"], ["x", "y"])
    assert np.allclose(p.difficulty(), 0.5 * np.array([3, 4]) + 0.5 * np.array([15, 15]))
    assert np.allclose(p.difficulty(("a", "x")), 0.5 * np.array([4, 5]) + 0.5 * np.array([20, 20]))


def test_tetrachoric_recovers_the_latent_correlation():
    from explore import bvn, tetrachoric

    for r in (-0.4, 0.0, 0.3, 0.7):
        for p1, p2 in ((0.1, 0.1), (0.4, 0.4), (0.1, 0.4)):
            from scipy.special import ndtri

            p11 = bvn(np.array(ndtri(p1)), np.array(ndtri(p2)), np.array(r))
            assert abs(tetrachoric(np.array(p1), np.array(p2), p11) - r) < 1e-4
