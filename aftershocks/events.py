from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def ex_ante_sigma(r: pd.Series, com: float = 60.0, min_periods: int = 60) -> pd.Series:
    return np.sqrt((r**2).ewm(com=com, min_periods=min_periods).mean().shift(1))


def standardized(r: pd.Series, com: float = 60.0, min_periods: int = 60) -> pd.Series:
    return r / ex_ante_sigma(r, com, min_periods)


def extremal_index(positions: np.ndarray) -> float:
    positions = np.sort(np.asarray(positions))
    n = len(positions)
    if n < 3:
        return 1.0
    gaps = np.diff(positions).astype(float)
    if gaps.max() <= 2:
        theta = 2.0 * gaps.sum() ** 2 / ((n - 1) * (gaps**2).sum())
    else:
        denom = ((gaps - 1) * (gaps - 2)).sum()
        theta = 2.0 * (gaps - 1).sum() ** 2 / ((n - 1) * denom) if denom > 0 else 1.0
    return float(min(1.0, max(theta, 1.0 / n)))


def decluster(positions: np.ndarray, theta: float | None = None) -> list[np.ndarray]:
    positions = np.sort(np.asarray(positions))
    n = len(positions)
    if n == 0:
        return []
    if n == 1:
        return [positions]
    theta = extremal_index(positions) if theta is None else theta
    n_clusters = int(np.ceil(theta * n))
    if n_clusters <= 1:
        return [positions]
    gaps = np.diff(positions)
    cutoff = np.sort(gaps)[::-1][n_clusters - 1] if n_clusters - 1 < len(gaps) else 0
    breaks = np.where(gaps > cutoff)[0]
    return np.split(positions, breaks + 1)


@dataclass(frozen=True)
class MarketEvents:
    market: str
    dates: pd.DatetimeIndex
    returns: np.ndarray
    sigma: np.ndarray
    z: np.ndarray

    @property
    def n(self) -> int:
        return len(self.returns)

    def exceedances(self, k: float, side: str = "down", start: int = 0, stop: int | None = None) -> np.ndarray:
        stop = self.n if stop is None else stop
        z = self.z[start:stop]
        if side == "down":
            hit = z < -k
        elif side == "up":
            hit = z > k
        else:
            hit = np.abs(z) > k
        return np.where(np.isfinite(z) & hit)[0] + start


def market_events(r: pd.Series, market: str, com: float = 60.0) -> MarketEvents:
    r = r.dropna()
    sigma = ex_ante_sigma(r, com)
    return MarketEvents(market, r.index, r.to_numpy(float), sigma.to_numpy(float), (r / sigma).to_numpy(float))


def main_shocks(ev: MarketEvents, k: float, before: int, after: int, side: str = "down") -> np.ndarray:
    hits = ev.exceedances(k, side)
    out = []
    for cluster in decluster(hits):
        main = cluster[np.argmax(np.abs(ev.z[cluster]))]
        if main - before >= 0 and main + after < ev.n:
            out.append(main)
    return np.asarray(out, dtype=int)
