import numpy as np
import pandas as pd

from commodity_vol import events
from commodity_vol import omori as aftershocks
from commodity_vol.arji import study


def test_ex_ante_sigma_has_no_lookahead():
    r = pd.Series(np.random.default_rng(0).standard_normal(300))
    shocked = r.copy()
    shocked.iloc[200] = 50.0
    a, b = events.ex_ante_sigma(r), events.ex_ante_sigma(shocked)
    assert np.allclose(a.iloc[:201].dropna(), b.iloc[:201].dropna())


def test_shock_profile_counts_aftershocks():
    idx = pd.bdate_range("1990-01-01", periods=3000)
    rng = np.random.default_rng(4)
    r = rng.standard_normal(3000) * 0.01
    r[1000] = -0.15
    r[1001:1011] = 0.06 * np.sign(rng.standard_normal(10))
    ev = events.market_events(pd.Series(r, index=idx), "x")
    prof = aftershocks.shock_profile([ev], k_main=6.0, k_after=2.0, horizon=250)
    assert prof.n_shocks == 1
    assert prof.counts[:10].sum() == 10


def test_decay_fit_prefers_power_law_for_omori_data():
    lags = np.arange(1, 251)
    rng = np.random.default_rng(0)
    counts = rng.poisson(2000 * (0.02 + 0.5 / (lags + 1.0) ** 1.1)).astype(float)
    fit = aftershocks.fit_decay(aftershocks.Profile(250, counts, 2000, 0.02 * 2000))
    assert fit.delta_nll < -10


def test_clustering_ratio_detects_clusters():
    rng = np.random.default_rng(5)
    iid = rng.standard_normal(20000)
    clustered = iid.copy()
    starts = rng.choice(np.arange(500, 19900, 40), 60, replace=False)
    for s in starts:
        clustered[s : s + 4] *= 8.0
    assert study.clustering_ratio([iid]) < 2.0
    assert study.clustering_ratio([clustered]) > 5.0
