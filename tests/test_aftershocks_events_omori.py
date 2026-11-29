import numpy as np
import pandas as pd
import pytest

from commodity_vol import events, omori


def test_ex_ante_sigma_has_no_lookahead():
    r = pd.Series(np.random.default_rng(0).standard_normal(300))
    base = events.ex_ante_sigma(r)
    shocked = r.copy()
    shocked.iloc[200] = 50.0
    alt = events.ex_ante_sigma(shocked)
    assert np.allclose(base.iloc[:201].dropna(), alt.iloc[:201].dropna())
    assert alt.iloc[201] > base.iloc[201]


def test_extremal_index_independent_and_clustered():
    rng = np.random.default_rng(1)
    independent = np.sort(rng.choice(200000, 400, replace=False))
    assert events.extremal_index(independent) > 0.8
    starts = np.sort(rng.choice(np.arange(0, 200000, 50), 100, replace=False))
    clustered = np.concatenate([s + np.arange(4) for s in starts])
    theta = events.extremal_index(clustered)
    assert 0.15 < theta < 0.4
    clusters = events.decluster(clustered)
    assert 80 <= len(clusters) <= 120


def test_main_shock_side_selection():
    idx = pd.bdate_range("2000-01-03", periods=800)
    r = pd.Series(np.random.default_rng(2).standard_normal(800) * 0.01, index=idx)
    r.iloc[400] = -0.2
    r.iloc[600] = 0.2
    ev = events.market_events(r, "x")
    down = events.main_shocks(ev, 6.0, 250, 100, "down")
    up = events.main_shocks(ev, 6.0, 250, 100, "up")
    assert list(down) == [400]
    assert list(up) == [600]


def _profile_from_rates(excess, baseline=0.02, n_shocks=2000, seed=0):
    rng = np.random.default_rng(seed)
    horizon = len(excess)
    counts = rng.poisson(n_shocks * (baseline + excess)).astype(float)
    return omori.Profile(horizon, counts, n_shocks, baseline * n_shocks)


def test_decay_fit_prefers_power_law_for_omori_data():
    lags = np.arange(1, 251)
    prof = _profile_from_rates(0.5 / (lags + 1.0) ** 1.1)
    fit = omori.fit_decay(prof)
    assert fit.delta_nll < -10
    assert fit.p == pytest.approx(1.1, abs=0.2)


def test_decay_fit_prefers_exponential_for_exponential_data():
    lags = np.arange(1, 251)
    prof = _profile_from_rates(0.2 * np.exp(-lags / 15.0))
    fit = omori.fit_decay(prof)
    assert fit.delta_nll > 0
    assert fit.tau == pytest.approx(15.0, rel=0.25)


def test_shock_profile_counts_aftershocks():
    idx = pd.bdate_range("1990-01-01", periods=3000)
    rng = np.random.default_rng(4)
    r = rng.standard_normal(3000) * 0.01
    r[1000] = -0.15
    r[1001:1011] = 0.06 * np.sign(rng.standard_normal(10))
    ev = events.market_events(pd.Series(r, index=idx), "x")
    prof = omori.shock_profile([ev], k_main=6.0, k_after=2.0, horizon=250)
    assert prof.n_shocks == 1
    assert prof.counts[:10].sum() == 10
    assert prof.years == [idx[1000].year]
