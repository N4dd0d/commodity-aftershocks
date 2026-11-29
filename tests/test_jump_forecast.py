import numpy as np
import pandas as pd

from commodity_vol import models
from commodity_vol.jump import forecast


def test_qlike_minimized_at_true_variance():
    rng = np.random.default_rng(0)
    r = rng.standard_normal(200000) * 2.0
    losses = [forecast.qlike(r, np.full_like(r, v)).mean() for v in (2.0, 4.0, 8.0)]
    assert np.argmin(losses) == 1


def test_newey_west_size():
    rng = np.random.default_rng(1)
    rej = [forecast.newey_west_t(rng.standard_normal(500), 5)[1] < 0.05 for _ in range(400)]
    assert 0.02 < np.mean(rej) < 0.09


def test_walk_forward_is_out_of_sample():
    truth = models.Fit("gjr_n", {"mu": 0.0, "omega": 0.03, "alpha": 0.07, "gamma": 0.03, "beta": 0.9}, 0.0, 0, 1.0)
    idx = pd.bdate_range("1990-01-01", periods=3000)
    r = pd.DataFrame({"a": models.simulate(truth, len(idx), 1)[0]}, index=idx)
    cfg = forecast.Settings(first_test="1997-01-01", refit_years=2, min_train=1500, models=("gjr_n", "gjr_t"), workers=1)
    pred, params = forecast.walk_forward(r, cfg, log=lambda _: None)
    assert pred.date.min() >= pd.Timestamp("1997-01-01")
    assert len(pred) == int((idx >= pd.Timestamp("1997-01-01")).sum())
    assert set(params.model) == {"gjr_n", "gjr_t"}
    scores = forecast.evaluate(pred, {"all": ["a"]}, names=("gjr_n", "gjr_t"), reference="gjr_n")
    assert scores.log_score.notna().all()


