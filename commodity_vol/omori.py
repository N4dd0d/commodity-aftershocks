from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import optimize

from .events import MarketEvents, main_shocks


@dataclass
class Profile:
    horizon: int
    counts: np.ndarray
    n_shocks: int = 0
    base: float = 0.0
    years: list = field(default_factory=list)
    per_shock: list = field(default_factory=list)

    @property
    def lags(self) -> np.ndarray:
        return np.arange(1, self.horizon + 1)

    @property
    def baseline(self) -> float:
        return self.base / max(self.n_shocks, 1)

    @property
    def excess_rate(self) -> np.ndarray:
        return self.counts / max(self.n_shocks, 1) - self.baseline

    def subset(self, idx) -> "Profile":
        idx = list(idx)
        counts = np.sum([self.per_shock[i][0] for i in idx], axis=0) if idx else np.zeros(self.horizon)
        base = float(np.sum([self.per_shock[i][1] for i in idx])) if idx else 0.0
        return Profile(self.horizon, counts, len(idx), base, [self.years[i] for i in idx], [self.per_shock[i] for i in idx])


def shock_profile(
    events: list[MarketEvents],
    k_main: float = 4.0,
    k_after: float = 2.0,
    horizon: int = 250,
    base_window: tuple[int, int] = (250, 60),
    side: str = "down",
) -> Profile:
    lags = np.arange(1, horizon + 1)
    prof = Profile(horizon, np.zeros(horizon))
    for ev in events:
        for i in main_shocks(ev, k_main, base_window[0], horizon, side):
            level = k_after * ev.sigma[i]
            hits = (np.abs(ev.returns[i + lags]) > level).astype(float)
            pre = np.abs(ev.returns[i - base_window[0] : i - base_window[1]])
            base = float(np.mean(pre > level))
            prof.counts += hits
            prof.base += base
            prof.n_shocks += 1
            prof.years.append(int(ev.dates[i].year))
            prof.per_shock.append((hits, base))
    return prof


POWER_PARAMS = 3
EXP_PARAMS = 2


@dataclass(frozen=True)
class DecayFit:
    p: float
    c: float
    K: float
    tau: float
    nll_power: float
    nll_exp: float

    @property
    def delta_nll(self) -> float:
        return self.nll_power - self.nll_exp

    @property
    def delta_aic(self) -> float:
        """AIC of the power law minus AIC of the exponential: three free parameters (K, c, p) against two (A, T)."""
        return 2.0 * self.delta_nll + 2.0 * (POWER_PARAMS - EXP_PARAMS)


def _poisson_nll(mu: np.ndarray, counts: np.ndarray) -> float:
    mu = np.maximum(mu, 1e-12)
    return float(np.sum(mu - counts * np.log(mu)))


def _best(fun, starts, bounds):
    best = None
    for x0 in starts:
        res = optimize.minimize(fun, x0, method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    return best


def fit_decay(prof: Profile) -> DecayFit:
    m, n0, counts, lags = prof.n_shocks, prof.baseline, prof.counts, prof.lags.astype(float)

    def power(th):
        return _poisson_nll(m * (n0 + np.exp(th[0]) / (lags + np.exp(th[1])) ** th[2]), counts)

    def expo(th):
        return _poisson_nll(m * (n0 + np.exp(th[0]) * np.exp(-lags / np.exp(th[1]))), counts)

    pw = _best(power, ([-1.0, 0.0, 1.0], [-2.0, 1.0, 0.5], [0.0, 2.0, 1.5]), [(-12, 6), (-3, 6), (0.01, 4.0)])
    ex = _best(expo, ([-1.0, 2.0], [-2.0, 3.0], [0.0, 1.0]), [(-12, 4), (-2, 9)])
    return DecayFit(float(pw.x[2]), float(np.exp(pw.x[1])), float(np.exp(pw.x[0])), float(np.exp(ex.x[1])), float(pw.fun), float(ex.fun))


def calendar_bootstrap(prof: Profile, n_boot: int = 500, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    years = np.asarray(prof.years)
    uniq = np.unique(years)
    by_year = {y: np.where(years == y)[0] for y in uniq}
    out = np.empty((n_boot, 2))
    for b in range(n_boot):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by_year[y] for y in draw])
        fit = fit_decay(prof.subset(idx))
        out[b] = (fit.p, fit.delta_nll)
    return out
