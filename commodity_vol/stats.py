"""Forecast-evaluation helpers shared by the three studies."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def refit_dates(index: pd.DatetimeIndex, first: str, years: int) -> list[pd.Timestamp]:
    out = []
    d = pd.Timestamp(first)
    while d <= index[-1]:
        out.append(d)
        d = d + pd.DateOffset(years=years)
    return out


def newey_west_t(d: np.ndarray, lags: int) -> tuple[float, float]:
    d = np.asarray(d, float)
    n = len(d)
    u = d - d.mean()
    s = u @ u / n
    for lag in range(1, lags + 1):
        s += 2.0 * (1.0 - lag / (lags + 1.0)) * (u[lag:] @ u[:-lag]) / n
    t = d.mean() / np.sqrt(s / n)
    return float(t), float(2.0 * stats.norm.sf(abs(t)))


def qlike(r: np.ndarray, var: np.ndarray) -> np.ndarray:
    return np.log(var) + r * r / var
