import pandas as pd

from commodity_vol import models
from commodity_vol.arji import forecast


def test_walk_forward_is_out_of_sample():
    truth = models.Fit("gjr_n", {"mu": 0.0, "omega": 0.03, "alpha": 0.07, "gamma": 0.03, "beta": 0.9}, 0.0, 0, 1.0)
    idx = pd.bdate_range("1990-01-01", periods=3000)
    r = pd.DataFrame({"a": models.simulate(truth, len(idx), 1)[0]}, index=idx)
    cfg = forecast.Settings(first_test="1997-01-01", refit_years=2, min_train=1500, models=("gjr_t", "jump_split"), workers=1)
    pred, params = forecast.walk_forward(r, cfg, log=lambda _: None)
    assert pred.date.min() >= pd.Timestamp("1997-01-01")
    assert len(pred) == int((idx >= pd.Timestamp("1997-01-01")).sum())
    assert set(params.model) == {"gjr_t", "jump_split"}
    assert pred[["tail_gjr_t", "tail_jump_split"]].stack().between(0, 1).all()
    scores = forecast.evaluate(pred, {"all": ["a"]}, names=("gjr_t", "jump_split"), reference="jump_split")
    assert scores.log_score.notna().all()
    assert scores.tail_log_loss.notna().all()


