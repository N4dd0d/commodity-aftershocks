import numpy as np
import pytest
from scipy import optimize

from commodity_vol.aftershocks import etas


@pytest.fixture(scope="module")
def synthetic():
    truth = etas.EtasParams(np.array([0.02, 0.05, 0.03]), 0.1, 0.8, 0.5, 1.4)
    sets = []
    for k, mu in enumerate(truth.mu):
        t, m = etas.simulate(mu, truth.K, truth.alpha, truth.c, truth.p, 20000.0, 0.5, seed=k)
        sets.append(etas.EventSet(str(k), t, m, 20000.0))
    return truth, sets


def test_gradient_matches_finite_differences(synthetic):
    truth, sets = synthetic
    theta = truth.theta() + 0.05
    analytic = etas.negloglik(theta, sets)[1]
    numeric = optimize.approx_fprime(theta, lambda x: etas.negloglik(x, sets)[0], 1e-6)
    assert np.allclose(analytic, numeric, rtol=1e-3, atol=1e-2)


def test_parameter_recovery(synthetic):
    truth, sets = synthetic
    fitted, nll = etas.fit(sets)
    marks = np.concatenate([s.marks for s in sets])
    assert abs(fitted.branching_ratio(marks) - truth.branching_ratio(marks)) < 0.15
    assert abs(fitted.p - truth.p) < 0.3
    assert np.allclose(fitted.mu, truth.mu, rtol=0.35)
    assert nll < etas.poisson_nll(sets)


def test_time_rescaling_is_exponential_under_truth(synthetic):
    truth, sets = synthetic
    gaps = etas.rescaled_gaps(sets, truth)
    stat, pvalue = etas.ks_exponential(gaps)
    assert pvalue > 0.01
    assert abs(gaps.mean() - 1.0) < 0.1


def test_poisson_process_has_no_excitation():
    rng = np.random.default_rng(3)
    t = np.sort(rng.uniform(0, 20000, 600))
    sets = [etas.EventSet("a", t, rng.exponential(0.5, 600), 20000.0)]
    fitted, nll = etas.fit(sets)
    assert fitted.branching_ratio(sets[0].marks) < 0.15
    assert etas.poisson_nll(sets) - nll < 6.0


def test_excitation_uses_only_past_events():
    prm = etas.EtasParams(np.array([0.01]), 0.2, 0.0, 1.0, 1.5)
    times = np.array([10.0, 20.0])
    marks = np.zeros(2)
    ex = etas.excitation(times, marks, np.array([5.0, 10.0, 11.0, 20.0, 21.0]), prm)
    assert ex[0] == 0.0
    assert ex[1] == 0.0
    assert ex[2] == pytest.approx(0.2 * 2.0**-1.5)
    assert ex[3] == pytest.approx(0.2 * 11.0**-1.5)
    assert ex[4] == pytest.approx(0.2 * 12.0**-1.5 + 0.2 * 2.0**-1.5)


def test_compensator_closed_form_matches_numeric_integral():
    prm = etas.EtasParams(np.array([0.03]), 0.15, 0.5, 0.7, 1.6)
    times = np.array([3.0, 8.0, 30.0])
    marks = np.array([0.2, 1.0, 0.4])
    lam = etas._compensator_at_events(times, marks, prm.mu[0], prm.K, prm.alpha, prm.c, prm.p)
    grid = np.linspace(0, 30.0, 60001)
    intensity = prm.mu[0] + np.array([np.sum(prm.K * np.exp(prm.alpha * marks[times < g]) * (g - times[times < g] + prm.c) ** -prm.p) for g in grid])
    assert lam[-1] == pytest.approx(np.trapezoid(intensity, grid), rel=1e-3)
