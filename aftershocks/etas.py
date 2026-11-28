from __future__ import annotations

from dataclasses import dataclass

import numba as nb
import numpy as np
from scipy import optimize, stats

P_MIN, P_MAX = 1.02, 8.0


@dataclass
class EventSet:
    market: str
    times: np.ndarray
    marks: np.ndarray
    horizon: float


@dataclass(frozen=True)
class EtasParams:
    mu: np.ndarray
    K: float
    alpha: float
    c: float
    p: float

    def theta(self) -> np.ndarray:
        return np.concatenate([np.log(self.mu), [np.log(self.K), self.alpha, np.log(self.c), self.p]])

    @classmethod
    def from_theta(cls, theta: np.ndarray, m: int) -> "EtasParams":
        theta = np.asarray(theta, float)
        return cls(np.exp(theta[:m]), float(np.exp(theta[m])), float(theta[m + 1]), float(np.exp(theta[m + 2])), float(theta[m + 3]))

    def kernel_mass(self) -> float:
        return self.K * self.c ** (1.0 - self.p) / (self.p - 1.0)

    def branching_ratio(self, marks: np.ndarray) -> float:
        return float(self.kernel_mass() * np.mean(np.exp(self.alpha * marks)))


@nb.njit(cache=True)
def _market_nll(times, marks, horizon, mu, K, alpha, c, p, grad, slot):
    n = times.shape[0]
    q = 1.0 - p
    nll = mu * horizon
    grad[slot] += mu * horizon
    for j in range(n):
        lam = mu
        dk = 0.0
        da = 0.0
        dc = 0.0
        dp = 0.0
        tj = times[j]
        for i in range(j):
            d = tj - times[i] + c
            phi = K * np.exp(alpha * marks[i]) * d ** (-p)
            lam += phi
            dk += phi
            da += phi * marks[i]
            dc += -p * phi * c / d
            dp += -phi * np.log(d)
        nll -= np.log(lam)
        grad[slot] -= mu / lam
        grad[-4] -= dk / lam
        grad[-3] -= da / lam
        grad[-2] -= dc / lam
        grad[-1] -= dp / lam
    lc = np.log(c)
    for i in range(n):
        w = K * np.exp(alpha * marks[i])
        L = horizon - times[i]
        if L <= 0.0:
            continue
        x = L + c
        lx = np.log(x)
        integral = (c**q - x**q) / (p - 1.0)
        g = w * integral
        nll += g
        grad[-4] += g
        grad[-3] += g * marks[i]
        grad[-2] += w * (x ** (-p) - c ** (-p)) * c
        prim_hi = x**q * (q * lx - 1.0) / (q * q)
        prim_lo = c**q * (q * lc - 1.0) / (q * q)
        grad[-1] += -w * (prim_hi - prim_lo)
    return nll


def negloglik(theta: np.ndarray, data: list[EventSet]) -> tuple[float, np.ndarray]:
    m = len(data)
    prm = EtasParams.from_theta(theta, m)
    grad = np.zeros(m + 4)
    total = 0.0
    for k, ev in enumerate(data):
        total += _market_nll(ev.times, ev.marks, ev.horizon, prm.mu[k], prm.K, prm.alpha, prm.c, prm.p, grad, k)
    return float(total), grad


def fit(data: list[EventSet], start: EtasParams | None = None) -> tuple[EtasParams, float]:
    m = len(data)
    rates = np.array([max(len(ev.times), 1) / ev.horizon for ev in data])
    bounds = [(-14.0, 2.0)] * m + [(-12.0, 10.0), (0.0, 3.0), (-6.0, 6.0), (P_MIN, P_MAX)]
    starts = []
    if start is not None:
        starts.append(np.clip(start.theta(), [b[0] for b in bounds], [b[1] for b in bounds]))
    for logk, logc, p in ((-2.5, 0.0, 1.3), (-3.5, 0.0, 1.1), (2.0, 2.5, 2.3)):
        starts.append(np.concatenate([np.log(0.5 * rates), [logk, 0.3, logc, p]]))
    best = None
    for x0 in starts:
        res = optimize.minimize(negloglik, x0, args=(data,), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 2000})
        if best is None or res.fun < best.fun:
            best = res
    return EtasParams.from_theta(best.x, m), float(best.fun)


def poisson_nll(data: list[EventSet]) -> float:
    total = 0.0
    for ev in data:
        n = len(ev.times)
        if n:
            rate = n / ev.horizon
            total += n - n * np.log(rate)
    return float(total)


@nb.njit(cache=True)
def _excitation(event_times, event_marks, grid, K, alpha, c, p):
    out = np.zeros(grid.shape[0])
    for g in range(grid.shape[0]):
        t = grid[g]
        s = 0.0
        for i in range(event_times.shape[0]):
            if event_times[i] >= t:
                break
            s += K * np.exp(alpha * event_marks[i]) * (t - event_times[i] + c) ** (-p)
        out[g] = s
    return out


def excitation(times: np.ndarray, marks: np.ndarray, grid: np.ndarray, prm: EtasParams) -> np.ndarray:
    order = np.argsort(times, kind="stable")
    return _excitation(np.asarray(times, float)[order], np.asarray(marks, float)[order], np.asarray(grid, float), prm.K, prm.alpha, prm.c, prm.p)


@nb.njit(cache=True)
def _compensator_at_events(times, marks, mu, K, alpha, c, p):
    n = times.shape[0]
    out = np.zeros(n)
    q = 1.0 - p
    for j in range(n):
        tj = times[j]
        s = mu * tj
        for i in range(j):
            s += K * np.exp(alpha * marks[i]) * (c**q - (tj - times[i] + c) ** q) / (p - 1.0)
        out[j] = s
    return out


def rescaled_gaps(data: list[EventSet], prm: EtasParams) -> np.ndarray:
    gaps = []
    for k, ev in enumerate(data):
        if len(ev.times) < 2:
            continue
        lam = _compensator_at_events(ev.times, ev.marks, prm.mu[k], prm.K, prm.alpha, prm.c, prm.p)
        gaps.append(np.diff(lam))
    return np.concatenate(gaps) if gaps else np.array([])


def ks_exponential(gaps: np.ndarray) -> tuple[float, float]:
    res = stats.kstest(gaps, "expon")
    return float(res.statistic), float(res.pvalue)


@nb.njit(cache=True)
def _simulate(mu, K, alpha, c, p, horizon, mark_scale, max_events, uniforms_seed):
    np.random.seed(uniforms_seed)
    times = np.empty(max_events)
    marks = np.empty(max_events)
    n = 0
    t = 0.0
    while n < max_events:
        bound = mu
        for i in range(n):
            bound += K * np.exp(alpha * marks[i]) * (t - times[i] + c) ** (-p)
        t += np.random.exponential(1.0 / bound)
        if t >= horizon:
            break
        lam = mu
        for i in range(n):
            lam += K * np.exp(alpha * marks[i]) * (t - times[i] + c) ** (-p)
        if np.random.uniform(0.0, 1.0) * bound <= lam:
            times[n] = t
            marks[n] = np.random.exponential(mark_scale)
            n += 1
    return times[:n].copy(), marks[:n].copy()


def simulate(mu: float, K: float, alpha: float, c: float, p: float, horizon: float, mark_scale: float, seed: int, max_events: int = 20000) -> tuple[np.ndarray, np.ndarray]:
    return _simulate(mu, K, alpha, c, p, float(horizon), mark_scale, max_events, seed)
