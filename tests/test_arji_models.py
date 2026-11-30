import numpy as np
import pytest
from arch import arch_model
from scipy import integrate

from commodity_vol import filters, models

SPLIT = {"mu": 0.02, "omega": 0.03, "alpha": 0.05, "gamma": 0.03, "beta": 0.92, "pi": 0.05, "m": -0.3, "s": 2.5, "rho": 0.6, "aj": 0.08, "gj": 0.0}
ARJI = {**SPLIT, "prho": 0.85, "pshare": 0.4}


def _fit(model, params, h0=1.0):
    return models.Fit(model, params, 0.0, 0, h0)


def _run(r, p, student=False):
    return filters.run(r, p["mu"], p["omega"], p["alpha"], p["gamma"], p["beta"], p["nu"], p["pi"], p["m"], p["s"], p["rho"], p["aj"], p["gj"], p["prho"], p["pg"], student, 1.0)


def test_mixture_density_integrates_to_one():
    p = models.full_params("jump_split", {**SPLIT, "omega": 1.0, "alpha": 0.0, "gamma": 0.0, "beta": 0.0, "aj": 0.0})
    grid = np.linspace(-40, 40, 200001)
    ll = _run(grid, p)[0]
    dens = np.exp(ll)
    assert np.trapezoid(dens, grid) == pytest.approx(1.0, abs=1e-6)
    mean = np.trapezoid(grid * dens, grid)
    assert mean == pytest.approx(p["mu"], abs=1e-6)
    assert np.trapezoid((grid - mean) ** 2 * dens, grid) == pytest.approx(models.mixture_moments(p), rel=1e-5)


def test_gjr_filter_matches_arch_package():
    rng = np.random.default_rng(0)
    r = rng.standard_normal(2000)
    params = {"mu": 0.01, "omega": 0.05, "alpha": 0.06, "gamma": 0.04, "beta": 0.9}
    res = arch_model(r, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="normal", rescale=False).fix(list(params.values()))
    h0 = float(res.conditional_volatility[0] ** 2)
    ll, h, *_ = models.loglik_path(r, "gjr_n", models.full_params("gjr_n", params), h0)
    assert np.allclose(h, res.conditional_volatility**2, rtol=1e-8)
    assert ll.sum() == pytest.approx(res.loglikelihood, rel=1e-8)


def test_constant_model_is_nested():
    rng = np.random.default_rng(1)
    r = rng.standard_normal(3000)
    const = _run(r, models.full_params("jump_split", SPLIT))
    dyn = _run(r, models.full_params("arji_split", {**SPLIT, "prho": 0.9, "pshare": 0.0}))
    assert np.allclose(const[0], dyn[0])
    assert np.allclose(dyn[4], SPLIT["pi"])


def test_jump_probability_stays_in_unit_interval_and_reacts():
    p = models.full_params("arji_split", {**ARJI, "prho": 0.99, "pshare": 1.0})
    r = np.concatenate([np.zeros(50) + 0.1, np.full(30, 20.0), np.zeros(200) + 0.1])
    pis = _run(r, p)[4]
    assert np.all((pis > 0) & (pis < 1))
    assert pis[80] > 0.5
    assert pis[-1] < pis[80]


def test_intensity_response_matches_filter_after_certain_jump():
    f = _fit("arji_split", ARJI)
    p = models.full_params("arji_split", ARJI)
    resp = models.intensity_response(f, 5)
    assert resp[0] == pytest.approx(p["pg"] * (1 - p["pi"]))
    assert resp[3] / resp[2] == pytest.approx(p["prho"])


def test_tail_probability_against_numerical_integral():
    f = _fit("arji_split", ARJI)
    p = models.full_params("arji_split", ARJI)
    path = {"h": np.array([2.0e-4]), "pi": np.array([0.2])}
    thr = np.array([0.04])
    prob = models.tail_probability(f, path, thr)[0]
    mu, sd, pi, m, sj = p["mu"] / 100, np.sqrt(2.0e-4), 0.2, p["m"], np.sqrt(1 + p["s"] ** 2)

    def dens(x):
        u = (x - mu) / sd + pi * m
        return ((1 - pi) * np.exp(-0.5 * u * u) + pi * np.exp(-0.5 * ((u - m) / sj) ** 2) / sj) / np.sqrt(2 * np.pi) / sd

    inside = integrate.quad(dens, -0.04, 0.04, limit=200)[0]
    assert prob == pytest.approx(1 - inside, abs=1e-7)


def test_student_tail_probability():
    f = _fit("gjr_t", {"mu": 0.0, "omega": 0.05, "alpha": 0.05, "gamma": 0.0, "beta": 0.9, "nu": 5.0})
    path = {"h": np.array([1e-4])}
    prob = models.tail_probability(f, path, np.array([0.03]))[0]
    rng = np.random.default_rng(2)
    z = rng.standard_t(5.0, 2_000_000) * np.sqrt(3.0 / 5.0) * 0.01
    assert prob == pytest.approx(np.mean(np.abs(z) > 0.03), abs=5e-4)


def test_recovery_of_self_excitation():
    truth = _fit("arji_split", {**ARJI, "prho": 0.9, "pshare": 0.5}, h0=1.0)
    r, jumps = models.simulate(truth, 15000, 4)
    fits = models.fit_family(r, ("jump_split", "arji_split"))
    dyn, const = fits["arji_split"], fits["jump_split"]
    p = models.full_params("arji_split", dyn.params)
    assert 2.0 * (dyn.loglik - const.loglik) > 10.0
    assert p["prho"] == pytest.approx(0.9, abs=0.08)
    assert p["pg"] == pytest.approx(0.45, abs=0.2)
    acf = np.corrcoef(jumps[:-1], jumps[1:])[0, 1]
    assert acf > 0.05


def test_constant_data_give_small_lr():
    truth = _fit("jump_split", SPLIT, h0=1.0)
    r, jumps = models.simulate(truth, 12000, 5)
    fits = models.fit_family(r, ("jump_split", "arji_split"))
    assert 2.0 * (fits["arji_split"].loglik - fits["jump_split"].loglik) < 9.0
    assert abs(np.corrcoef(jumps[:-1], jumps[1:])[0, 1]) < 0.03


def test_nested_fits_never_below_smaller_model():
    truth = _fit("jump_split", SPLIT, h0=1.0)
    r, _ = models.simulate(truth, 6000, 6)
    fits = models.fit_family(r, models.ORDER)
    assert fits["jump_split"].loglik >= fits["jump_equal"].loglik - 1e-6
    assert fits["arji_split"].loglik >= fits["jump_split"].loglik - 1e-6
    assert fits["arji_equal"].loglik >= fits["jump_equal"].loglik - 1e-6


def test_filter_feeds_the_demeaned_return_into_both_channels():
    """The filter must update the variance with the same shock that the simulator uses, r - mu."""
    import math

    from commodity_vol import filters

    p = dict(mu=0.03, omega=0.05, alpha=0.04, gamma=0.03, beta=0.9, nu=0.0, pbar=0.08, m=-0.6, s=2.0, rho=0.6, aj=0.1, gj=0.05, prho=0.9, pg=0.3)
    r, _ = filters.simulate(400, p["mu"], p["omega"], p["alpha"], p["gamma"], p["beta"], p["nu"], p["pbar"], p["m"], p["s"], p["rho"], p["aj"], p["gj"], p["prho"], p["pg"], False, 1.5, 0, 3)
    ll, h, w, eps, pis = filters.run(r, p["mu"], p["omega"], p["alpha"], p["gamma"], p["beta"], p["nu"], p["pbar"], p["m"], p["s"], p["rho"], p["aj"], p["gj"], p["prho"], p["pg"], False, 1.5)
    hc, hj, pi = 1.5, 0.0, p["pbar"]
    sj = math.sqrt(1 + p["s"] ** 2)
    for t in range(len(r)):
        assert h[t] == pytest.approx(hc + hj, rel=1e-10)
        e = r[t] - p["mu"]
        u = e / math.sqrt(hc + hj) + pi * p["m"]
        a = (1 - pi) * math.exp(-0.5 * u * u)
        b = pi * math.exp(-0.5 * ((u - p["m"]) / sj) ** 2) / sj
        wt = b / (a + b)
        assert eps[t] == pytest.approx(e, rel=1e-12)
        neg = 1.0 if e < 0 else 0.0
        hc = p["omega"] + p["beta"] * hc + (p["alpha"] + p["gamma"] * neg) * (1 - wt) * e * e
        hj = p["rho"] * hj + (p["aj"] + p["gj"] * neg) * wt * e * e
        pi = (1 - p["prho"]) * p["pbar"] + (p["prho"] - p["pg"]) * pi + p["pg"] * wt
