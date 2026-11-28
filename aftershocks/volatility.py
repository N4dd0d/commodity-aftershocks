from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model
from arch.univariate import StudentsT
from scipy import stats

MODELS = ("gjr", "figarch", "gjr_rolling")
SCALE = 100.0


def _spec(r: np.ndarray, kind: str):
    if kind == "figarch":
        return arch_model(r, mean="Constant", vol="FIGARCH", p=1, q=1, dist="t", rescale=False)
    return arch_model(r, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t", rescale=False)


def fit(r: np.ndarray, kind: str) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = _spec(SCALE * np.asarray(r, float), kind).fit(disp="off", show_warning=False)
    return res.params


def filter_sigma(r: np.ndarray, kind: str, params: pd.Series) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = _spec(SCALE * np.asarray(r, float), kind).fix(params)
    return np.asarray(res.conditional_volatility) / SCALE


def simulate(params: pd.Series, n: int, kind: str, seed: int) -> np.ndarray:
    model = _spec(np.zeros(10), kind)
    model.distribution = StudentsT(seed=np.random.default_rng(seed))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = model.simulate(params, n, burn=1000)
    return sim["data"].to_numpy() / SCALE


def tail_probability(nu: float, k: float) -> float:
    scale = np.sqrt(nu / (nu - 2.0))
    return float(2.0 * stats.t.sf(k * scale, nu))
