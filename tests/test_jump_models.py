import math

import numpy as np
import pytest
from arch import arch_model

from commodity_vol import filters, models


def _fit(model, params, h0=1.0):
    return models.Fit(model, params, 0.0, 0, h0)


SPLIT = {"mu": 0.02, "omega": 0.03, "alpha": 0.05, "gamma": 0.03, "beta": 0.92, "pi": 0.05, "m": -0.3, "s": 2.5, "rho": 0.6, "aj": 0.08, "gj": 0.0}


def test_gaussian_mixture_density_integrates_to_one():
    p = models.full_params("jump_split", SPLIT)
    grid = np.linspace(-40, 40, 200001)
    ll = filters.run(grid, p["mu"], 1.0, 0.0, 0.0, 0.0, 1e6, p["pi"], p["m"], p["s"], 0.0, 0.0, 0.0, 0.0, 0.0, False, 1.0)[0]
    assert np.trapezoid(np.exp(ll), grid) == pytest.approx(1.0, abs=1e-6)
    kappa = models.mixture_moments(p)
    mean = np.trapezoid(grid * np.exp(ll), grid)
    var = np.trapezoid((grid - mean) ** 2 * np.exp(ll), grid)
    assert mean == pytest.approx(p["mu"], abs=1e-6)
    assert var == pytest.approx(kappa, rel=1e-5)


def test_student_density_integrates_to_one():
    grid = np.linspace(-200, 200, 400001)
    ll = filters.run(grid, 0.0, 1.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, 1.0)[0]
    assert np.trapezoid(np.exp(ll), grid) == pytest.approx(1.0, abs=1e-4)


def test_gjr_filter_matches_arch_package():
    rng = np.random.default_rng(0)
    r = rng.standard_normal(2000)
    params = {"mu": 0.01, "omega": 0.05, "alpha": 0.06, "gamma": 0.04, "beta": 0.9}
    am = arch_model(r, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="normal", rescale=False)
    res = am.fix([params["mu"], params["omega"], params["alpha"], params["gamma"], params["beta"]])
    h0 = float(res.conditional_volatility[0] ** 2)
    p = models.full_params("gjr_n", params)
    ll, h, _, _, _ = models.loglik_path(r, "gjr_n", p, h0)
    assert np.allclose(h, res.conditional_volatility**2, rtol=1e-8)
    assert ll.sum() == pytest.approx(res.loglikelihood, rel=1e-8)


def test_equal_channels_collapse_to_single_recursion():
    rng = np.random.default_rng(1)
    r = rng.standard_normal(3000) * 1.5
    eq = models.full_params("jump_equal", {k: SPLIT[k] for k in models.FREE["jump_equal"]})
    ll_a, h_a, w_a, e_a, _ = models.loglik_path(r, "jump_equal", eq, 2.0)
    h = np.empty_like(r)
    hc = 2.0
    for t in range(len(r)):
        h[t] = hc
        neg = 1.0 if e_a[t] < 0 else 0.0
        hc = eq["omega"] + eq["beta"] * hc + (eq["alpha"] + eq["gamma"] * neg) * e_a[t] ** 2
    assert np.allclose(h_a, h, rtol=1e-10)


def test_jump_probability_rises_with_size():
    f = _fit("jump_split", SPLIT)
    w = models.jump_probability(f, np.array([0.5, 2.0, 4.0, 8.0]))
    assert np.all(np.diff(w) > 0)
    assert w[0] < 0.05 and w[-1] > 0.99


def test_impulse_decays_faster_with_split_channel():
    split = _fit("jump_split", SPLIT)
    equal = _fit("jump_equal", {k: SPLIT[k] for k in models.FREE["jump_equal"]})
    a, b = models.impulse(split, 6.0, 40), models.impulse(equal, 6.0, 40)
    assert a[19] < b[19]
    assert np.all(np.diff(a) <= 1e-12)


def test_persistence_of_gjr():
    p = models.full_params("gjr_n", {"alpha": 0.05, "gamma": 0.04, "beta": 0.9})
    assert models.persistence(p) == pytest.approx(0.97)


@pytest.mark.parametrize("seed", [3])
def test_parameter_recovery_split(seed):
    truth = _fit("jump_split", SPLIT, h0=1.0)
    r, jumps = models.simulate(truth, 12000, seed)
    f = models.fit(r, "jump_split")
    p = f.params
    assert p["pi"] == pytest.approx(SPLIT["pi"], abs=0.025)
    assert p["s"] == pytest.approx(SPLIT["s"], rel=0.3)
    assert p["beta"] == pytest.approx(SPLIT["beta"], abs=0.04)
    assert p["rho"] < 0.85
    eq = models.fit(r, "jump_equal")
    assert 2.0 * (f.loglik - eq.loglik) > 7.8
    w = models.filtered(r, f)["w"]
    assert w[jumps == 1].mean() > 4.0 * w[jumps == 0].mean()
    assert np.mean(jumps[w > 0.5]) > 0.8


def test_equal_data_do_not_reject_equal_model():
    eq = {k: SPLIT[k] for k in models.FREE["jump_equal"]}
    truth = _fit("jump_equal", eq, h0=1.0)
    r, _ = models.simulate(truth, 12000, 5)
    split = models.fit(r, "jump_split")
    equal = models.fit(r, "jump_equal")
    assert 2.0 * (split.loglik - equal.loglik) < 11.3
    assert math.isfinite(split.aic)
