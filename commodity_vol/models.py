from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats

from . import filters

SCALE = 100.0
ORDER = ("gjr_n", "gjr_t", "jump_equal", "jump_none", "jump_split", "arji_equal", "arji_split")
DYNAMIC = ("arji_equal", "arji_split")
STUDENT = ("gjr_t",)

BASE = ("mu", "omega", "alpha", "gamma", "beta")
JUMP = ("pi", "m", "s")
FREE = {
    "gjr_n": BASE,
    "gjr_t": BASE + ("nu",),
    "jump_equal": BASE + JUMP,
    "jump_none": BASE + JUMP,
    "jump_split": BASE + JUMP + ("rho", "aj", "gj"),
    "arji_equal": BASE + JUMP + ("prho", "pshare"),
    "arji_split": BASE + JUMP + ("rho", "aj", "gj", "prho", "pshare"),
}

BOUNDS = {
    "mu": (-1.0, 1.0),
    "omega": (1e-6, 5.0),
    "alpha": (0.0, 0.5),
    "gamma": (-0.3, 0.5),
    "beta": (0.0, 0.9995),
    "nu": (2.2, 100.0),
    "pi": (1e-4, 0.5),
    "m": (-3.0, 3.0),
    "s": (0.3, 12.0),
    "rho": (0.0, 0.9995),
    "aj": (0.0, 1.5),
    "gj": (-1.5, 1.5),
    "prho": (0.0, 0.999),
    "pshare": (0.0, 1.0),
}

DEFAULTS = {
    "mu": 0.0,
    "omega": 0.02,
    "alpha": 0.05,
    "gamma": 0.0,
    "beta": 0.92,
    "nu": 1e6,
    "pi": 0.0,
    "m": 0.0,
    "s": 1.0,
    "rho": 0.0,
    "aj": 0.0,
    "gj": 0.0,
    "prho": 0.0,
    "pshare": 0.0,
}

LIMIT = 0.999


@dataclass
class Fit:
    model: str
    params: dict
    loglik: float
    nobs: int
    h0: float

    @property
    def k(self) -> int:
        return len(FREE[self.model])

    @property
    def aic(self) -> float:
        return 2.0 * self.k - 2.0 * self.loglik

    @property
    def bic(self) -> float:
        return self.k * math.log(self.nobs) - 2.0 * self.loglik


def full_params(model: str, values: dict) -> dict:
    p = dict(DEFAULTS)
    p.update(values)
    if model in ("jump_equal", "arji_equal"):
        p["rho"], p["aj"], p["gj"] = p["beta"], p["alpha"], p["gamma"]
    if model == "jump_none":
        p["rho"], p["aj"], p["gj"] = 0.0, 0.0, 0.0
    p["pg"] = p["prho"] * p["pshare"]
    return p


def mixture_moments(p: dict, pi: float | np.ndarray | None = None):
    pi = p["pi"] if pi is None else pi
    m, s = p["m"], p["s"]
    return 1.0 + pi * (m * m + s * s) - (pi * m) ** 2


def feedback_matrix(p: dict) -> np.ndarray:
    if p["pi"] <= 0.0:
        return np.array([[p["beta"] + p["alpha"] + 0.5 * p["gamma"], 0.0], [0.0, 0.0]])
    a = (p["alpha"] + 0.5 * p["gamma"]) * (1.0 - p["pi"])
    b = (p["aj"] + 0.5 * p["gj"]) * p["pi"] * (1.0 + p["m"] ** 2 + p["s"] ** 2)
    return np.array([[p["beta"] + a, a], [b, p["rho"] + b]])


def persistence(p: dict) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(feedback_matrix(p)))))


def penalty(p: dict) -> float:
    gap = max(0.0, persistence(p) - LIMIT) + max(0.0, -(p["alpha"] + p["gamma"])) + max(0.0, -(p["aj"] + p["gj"]))
    return 1e6 * gap * gap


def valid(p: dict) -> bool:
    return penalty(p) == 0.0


def half_life(x: float) -> float:
    return math.log(0.5) / math.log(x) if 0.0 < x < 1.0 else float("inf")


def loglik_path(r: np.ndarray, model: str, p: dict, h0: float):
    return filters.run(
        np.asarray(r, float),
        p["mu"],
        p["omega"],
        p["alpha"],
        p["gamma"],
        p["beta"],
        p["nu"],
        p["pi"],
        p["m"],
        p["s"],
        p["rho"],
        p["aj"],
        p["gj"],
        p["prho"],
        p["pg"],
        model in STUDENT,
        h0,
    )


def _objective(x, r, model, names, h0):
    p = full_params(model, dict(zip(names, x)))
    pen = penalty(p)
    if p["alpha"] + p["gamma"] < 0.0 or p["aj"] + p["gj"] < 0.0:
        p["gamma"] = max(p["gamma"], -p["alpha"])
        p["gj"] = max(p["gj"], -p["aj"])
    total = loglik_path(r, model, p, h0)[0].sum()
    if not np.isfinite(total):
        return 1e10
    return -float(total) + pen


def _starts(model: str, var: float, mean: float) -> list[dict]:
    base = {"mu": mean, "omega": 0.03 * var, "alpha": 0.05, "gamma": 0.02, "beta": 0.92, "nu": 6.0}
    jump = {"pi": 0.05, "m": 0.0, "s": 2.5}
    split = {"rho": 0.6, "aj": 0.05, "gj": 0.0}
    dyn = {"prho": 0.9, "pshare": 0.3}
    if model in ("gjr_n", "gjr_t"):
        return [base, {**base, "alpha": 0.08, "beta": 0.88, "omega": 0.05 * var}]
    out = [{**base, **jump, **split, **dyn}, {**base, **jump, **split, **dyn, "pi": 0.02, "s": 4.0, "beta": 0.95, "omega": 0.02 * var, "rho": 0.9, "aj": 0.02}]
    return out


def fit(r: np.ndarray, model: str, warm: dict | None = None, h0: float | None = None, extra: list[dict] | None = None, scaled: bool = False) -> Fit:
    r = np.asarray(r, float) if scaled else SCALE * np.asarray(r, float)
    var = float(np.var(r))
    h0 = var if h0 is None else h0
    names = FREE[model]
    bounds = [BOUNDS[n] for n in names]
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    starts = (extra or []) + ([dict(warm)] if warm else _starts(model, var, float(np.mean(r))))
    best = None
    for start in starts:
        x0 = np.clip(np.array([start.get(n, DEFAULTS[n]) for n in names], float), lo + 1e-6, hi - 1e-6)
        if _objective(x0, r, model, names, h0) >= 1e10:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = optimize.minimize(_objective, x0, args=(r, model, names, h0), method="L-BFGS-B", bounds=bounds, options={"maxiter": 3000})
        if best is None or res.fun < best.fun:
            best = res
    if best is None:
        raise RuntimeError(f"no valid starting point for {model}")
    params = dict(zip(names, map(float, best.x)))
    ll = float(loglik_path(r, model, full_params(model, params), h0)[0].sum())
    return Fit(model, params, ll, len(r), h0)


def nested_starts(model: str, fits: dict) -> list[dict]:
    out = []
    if model in ("jump_equal", "jump_none") and "gjr_n" in fits:
        g = fits["gjr_n"].params
        out.append({**g, "beta": min(g["beta"], 0.95) - 0.02, "pi": 0.03, "m": 0.0, "s": 2.5})
    if model == "jump_split" and "jump_equal" in fits:
        e = fits["jump_equal"].params
        out.append({**e, "rho": e["beta"], "aj": e["alpha"], "gj": e["gamma"]})
        out.append({**e, "rho": 0.7, "aj": e["alpha"] + 0.05, "gj": 0.0})
    if model == "jump_split" and "jump_none" in fits:
        out.append({**fits["jump_none"].params, "rho": 0.5, "aj": 0.01, "gj": 0.0})
    if model == "jump_none" and "jump_equal" in fits:
        out.append(dict(fits["jump_equal"].params))
    if model == "arji_equal" and "jump_equal" in fits:
        e = fits["jump_equal"].params
        out.append({**e, "prho": 0.0, "pshare": 0.0})
        out.append({**e, "prho": 0.9, "pshare": 0.2})
    if model == "arji_split":
        if "jump_split" in fits:
            sp = fits["jump_split"].params
            out.append({**sp, "prho": 0.0, "pshare": 0.0})
            out.append({**sp, "prho": 0.9, "pshare": 0.2})
            out.append({**sp, "prho": 0.98, "pshare": 0.05})
        if "arji_equal" in fits:
            e = fits["arji_equal"].params
            out.append({**e, "rho": e["beta"], "aj": e["alpha"], "gj": e["gamma"]})
    return out


def fit_family(r: np.ndarray, names=ORDER, warm: dict | None = None) -> dict:
    need = set(names)
    if "arji_split" in need:
        need |= {"jump_split", "arji_equal"}
    if "arji_equal" in need or "jump_split" in need:
        need.add("jump_equal")
    if "jump_equal" in need:
        need.add("gjr_n")
    fits = {}
    for m in ORDER:
        if m in need:
            prior = (warm or {}).get(m)
            extra = nested_starts(m, fits)
            fits[m] = fit(r, m, prior, extra=extra[:1] if prior else extra)
    return fits


def filtered(r: np.ndarray, f: Fit) -> dict:
    p = full_params(f.model, f.params)
    ll, h, w, eps, pis = loglik_path(SCALE * np.asarray(r, float), f.model, p, f.h0)
    kappa = mixture_moments(p, pis) if p["pi"] > 0 else np.ones_like(h)
    return {"ll": ll - math.log(SCALE), "h": h / SCALE**2, "var": kappa * h / SCALE**2, "w": w, "pi": pis, "eps": eps / SCALE}


def simulate(f: Fit, n: int, seed: int, burn: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    p = full_params(f.model, f.params)
    x, jumps = filters.simulate(
        n,
        p["mu"],
        p["omega"],
        p["alpha"],
        p["gamma"],
        p["beta"],
        p["nu"],
        p["pi"],
        p["m"],
        p["s"],
        p["rho"],
        p["aj"],
        p["gj"],
        p["prho"],
        p["pg"],
        f.model in STUDENT,
        f.h0,
        burn,
        seed,
    )
    return x / SCALE, jumps


def tail_probability(f: Fit, path: dict, threshold: np.ndarray) -> np.ndarray:
    p = full_params(f.model, f.params)
    mu = p["mu"] / SCALE
    sd = np.sqrt(path["h"])
    hi = (threshold - mu) / sd
    lo = (-threshold - mu) / sd
    if f.model in STUDENT:
        nu = p["nu"]
        k = math.sqrt(nu / (nu - 2.0))
        return stats.t.sf(hi * k, nu) + stats.t.cdf(lo * k, nu)
    pi = path["pi"]
    shift = pi * p["m"]
    sj = math.sqrt(1.0 + p["s"] ** 2)
    diff = stats.norm.sf(hi + shift) + stats.norm.cdf(lo + shift)
    jump = stats.norm.sf((hi + shift - p["m"]) / sj) + stats.norm.cdf((lo + shift - p["m"]) / sj)
    return (1.0 - pi) * diff + pi * jump


def intensity_response(f: Fit, horizon: int = 60) -> np.ndarray:
    p = full_params(f.model, f.params)
    out = np.empty(horizon)
    x = 1.0 - p["pi"]
    for j in range(horizon):
        out[j] = p["pg"] * x * (p["prho"] ** j)
    return out


def impulse(f: Fit, k: float, horizon: int = 120, sign: float = -1.0) -> np.ndarray:
    p = full_params(f.model, f.params)
    kappa = mixture_moments(p)
    m, s, pi = p["m"], p["s"], p["pi"]
    eps = sign * k * math.sqrt(kappa)
    if pi > 0.0:
        u = eps + pi * m
        sj = math.sqrt(1.0 + s * s)
        a = (1.0 - pi) * math.exp(-0.5 * u * u)
        b = pi * math.exp(-0.5 * ((u - m) / sj) ** 2) / sj
        w = b / (a + b)
    else:
        w = 0.0
    neg = 1.0 if eps < 0.0 else 0.0
    e2 = eps * eps
    state = np.array([(p["alpha"] + p["gamma"] * neg) * (1.0 - w) * e2, (p["aj"] + p["gj"] * neg) * w * e2])
    M = feedback_matrix(p)
    out = np.empty(horizon)
    for j in range(horizon):
        out[j] = state.sum()
        state = M @ state
    return out


def jump_probability(f: Fit, z: np.ndarray) -> np.ndarray:
    p = full_params(f.model, f.params)
    if p["pi"] <= 0.0:
        return np.zeros_like(np.asarray(z, float))
    kappa = mixture_moments(p)
    u = np.asarray(z, float) * math.sqrt(kappa) + p["pi"] * p["m"]
    sj = math.sqrt(1.0 + p["s"] ** 2)
    a = (1.0 - p["pi"]) * np.exp(-0.5 * u * u)
    b = p["pi"] * np.exp(-0.5 * ((u - p["m"]) / sj) ** 2) / sj
    return b / (a + b)
