import numpy as np
import pandas as pd

from commodity_vol import data
from commodity_vol.aftershocks import forecast, volatility


def test_tail_probability_matches_simulation():
    rng = np.random.default_rng(0)
    nu = 5.0
    z = rng.standard_t(nu, 2_000_000) / np.sqrt(nu / (nu - 2))
    assert abs(np.mean(np.abs(z) > 2.5) - volatility.tail_probability(nu, 2.5)) < 5e-4


def test_newey_west_t_size():
    rng = np.random.default_rng(1)
    rejections = [forecast.newey_west_t(rng.standard_normal(500), 5)[1] < 0.05 for _ in range(400)]
    assert 0.02 < np.mean(rejections) < 0.09


def test_log_loss_bounds():
    y = np.array([0.0, 1.0])
    assert np.all(np.isfinite(forecast.log_loss(y, np.array([1.0, 0.0]))))


def test_refit_dates_cover_sample():
    idx = pd.bdate_range("1990-01-01", "2001-06-30")
    dates = forecast.refit_dates(idx, "1995-01-01", 2)
    assert dates[0] == pd.Timestamp("1995-01-01")
    assert dates[-1] == pd.Timestamp("2001-01-01")


def test_simulation_is_reproducible():
    params = pd.Series({"mu": 0.05, "omega": 0.05, "alpha[1]": 0.06, "gamma[1]": 0.02, "beta[1]": 0.9, "nu": 6.0})
    a = volatility.simulate(params, 300, "gjr", 11)
    b = volatility.simulate(params, 300, "gjr", 11)
    assert np.array_equal(a, b)


def test_walk_forward_on_synthetic_panel():
    params = pd.Series({"mu": 0.0, "omega": 0.03, "alpha[1]": 0.07, "gamma[1]": 0.03, "beta[1]": 0.9, "nu": 6.0})
    idx = pd.bdate_range("1990-01-01", periods=3200)
    panel = pd.DataFrame({f"m{k}": volatility.simulate(params, len(idx), "gjr", k) for k in range(2)}, index=idx)
    cfg = forecast.Settings(first_test="1998-01-01", refit_years=2, min_train=1500, models=("gjr",))
    pred, fits = forecast.walk_forward(panel, cfg, log=lambda _: None)
    assert pred.date.min() >= pd.Timestamp("1998-01-01")
    assert set(pred.model) == {"gjr"}
    assert pred[["p_base", "p_etas"]].apply(lambda s: s.between(0, 1).all()).all()
    assert len(fits) >= 1
    scores = forecast.evaluate(pred, {"all": list(panel.columns)})
    assert abs(scores.ll_gain_pct.iloc[0]) < 5.0


def test_market_groups_partition():
    cols = list(data.MARKETS)
    groups = data.market_groups(cols)
    sectors = [g for g in groups if g in data.SECTORS]
    assert sorted(sum((groups[g] for g in sectors), [])) == sorted(cols)
    assert not set(groups["no daily limits"]) & data.DAILY_LIMIT_MARKETS
