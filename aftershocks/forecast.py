from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from . import etas, volatility
from .events import ex_ante_sigma


@dataclass(frozen=True)
class Settings:
    first_test: str = "1995-01-01"
    refit_years: int = 2
    min_train: int = 1500
    event_com: float = 250.0
    event_threshold: float = 3.0
    target_k: float = 2.5
    rolling_window: int = 504
    rolling_step: int = 126
    hac_lags: int = 10
    models: tuple = volatility.MODELS


def etas_events(r: pd.Series, com: float, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    z = (r / ex_ante_sigma(r, com)).to_numpy()
    hit = np.where(np.isfinite(z) & (np.abs(z) > threshold))[0]
    return hit.astype(float), np.abs(z[hit]) - threshold


def rolling_sigma(r: np.ndarray, window: int, step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(r)
    sigma = np.full(n, np.nan)
    mu = np.full(n, np.nan)
    nu = np.full(n, np.nan)
    for s in range(window, n, step):
        e = min(s + step, n)
        params = volatility.fit(r[s - window : s], "gjr")
        path = volatility.filter_sigma(r[s - window : e], "gjr", params)
        sigma[s:e] = path[window:]
        mu[s:e] = params["mu"] / volatility.SCALE
        nu[s:e] = params["nu"]
    return sigma, mu, nu


def refit_dates(index: pd.DatetimeIndex, first: str, years: int) -> list[pd.Timestamp]:
    out = []
    d = pd.Timestamp(first)
    while d <= index[-1]:
        out.append(d)
        d = d + pd.DateOffset(years=years)
    return out


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _fit_logistic(y: np.ndarray, offset: np.ndarray, x: np.ndarray | None) -> np.ndarray:
    X = np.ones((len(y), 1)) if x is None else np.column_stack([np.ones(len(y)), x])
    res = sm.GLM(y, X, family=sm.families.Binomial(), offset=offset).fit()
    return np.asarray(res.params)


def _predict(coef: np.ndarray, offset: np.ndarray, x: np.ndarray | None) -> np.ndarray:
    eta = offset + coef[0] + (0.0 if x is None else coef[1] * x)
    return 1.0 / (1.0 + np.exp(-eta))


def walk_forward(returns: pd.DataFrame, cfg: Settings = Settings(), log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    series = {c: returns[c].dropna() for c in returns.columns}
    events = {c: etas_events(s, cfg.event_com, cfg.event_threshold) for c, s in series.items()}
    rolling = {}
    if "gjr_rolling" in cfg.models:
        for c, s in series.items():
            rolling[c] = rolling_sigma(s.to_numpy(), cfg.rolling_window, cfg.rolling_step)
        log("rolling GJR done")
    dates = refit_dates(returns.index, cfg.first_test, cfg.refit_years)
    frames = []
    etas_rows = []
    start = None
    prm = None
    for b, T in enumerate(dates):
        end = dates[b + 1] if b + 1 < len(dates) else returns.index[-1] + pd.Timedelta(days=1)
        active = [c for c, s in series.items() if (s.index < T).sum() >= cfg.min_train and (s.index >= T).any() and (s.index < end).any()]
        if not active:
            continue
        cut = {c: int((series[c].index < T).sum()) for c in active}
        stop = {c: int((series[c].index < end).sum()) for c in active}
        sets = []
        for c in active:
            t, m = events[c]
            keep = t < cut[c]
            sets.append(etas.EventSet(c, t[keep], m[keep], float(cut[c])))
        guess = None
        if start is not None:
            fill = float(np.median(list(start.values())))
            guess = etas.EtasParams(np.array([start.get(c, fill) for c in active]), prm.K, prm.alpha, prm.c, prm.p)
        prm, nll = etas.fit(sets, guess)
        start = dict(zip(active, prm.mu))
        marks = np.concatenate([s.marks for s in sets])
        etas_rows.append(
            {
                "refit": T.date(),
                "markets": len(active),
                "events": int(sum(len(s.times) for s in sets)),
                "K": prm.K,
                "alpha": prm.alpha,
                "c": prm.c,
                "p": prm.p,
                "branching": prm.branching_ratio(marks),
                "lr_vs_poisson": 2.0 * (etas.poisson_nll(sets) - nll),
            }
        )
        feats = {}
        for k, c in enumerate(active):
            t, m = events[c]
            grid = np.arange(stop[c], dtype=float)
            ex = etas.excitation(t[t < stop[c]], m[t < stop[c]], grid, prm)
            feats[c] = np.log1p(ex / prm.mu[k])
        for model in cfg.models:
            train, test = [], []
            for c in active:
                r = series[c].to_numpy()[: stop[c]]
                if model == "gjr_rolling":
                    sig, mu, nu = (a[: stop[c]] for a in rolling[c])
                else:
                    params = volatility.fit(r[: cut[c]], model)
                    sig = volatility.filter_sigma(r, model, params)
                    mu = np.full(len(r), params["mu"] / volatility.SCALE)
                    nu = np.full(len(r), params["nu"])
                z = np.abs(r - mu) / sig
                p0 = np.array([volatility.tail_probability(v, cfg.target_k) if np.isfinite(v) else np.nan for v in nu])
                df = pd.DataFrame(
                    {
                        "date": series[c].index[: stop[c]],
                        "market": c,
                        "y": (z > cfg.target_k).astype(float),
                        "offset": _logit(p0),
                        "x": feats[c],
                    }
                )
                df = df[np.isfinite(z) & np.isfinite(p0)]
                df = df.iloc[250:] if model != "gjr_rolling" else df
                train.append(df[df.date < T])
                test.append(df[df.date >= T])
            tr = pd.concat(train)
            te = pd.concat(test)
            if tr.empty or te.empty:
                continue
            cb = _fit_logistic(tr.y.to_numpy(), tr.offset.to_numpy(), None)
            ca = _fit_logistic(tr.y.to_numpy(), tr.offset.to_numpy(), tr.x.to_numpy())
            te = te.assign(
                model=model,
                p_raw=1.0 / (1.0 + np.exp(-te.offset.to_numpy())),
                p_base=_predict(cb, te.offset.to_numpy(), None),
                p_etas=_predict(ca, te.offset.to_numpy(), te.x.to_numpy()),
                b_etas=ca[1],
            )
            frames.append(te.drop(columns="offset"))
        log(f"block {T.date()}: {len(active)} markets, ETAS p={prm.p:.2f} c={prm.c:.2f} n={etas_rows[-1]['branching']:.2f}")
    return pd.concat(frames, ignore_index=True), pd.DataFrame(etas_rows)


def log_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def newey_west_t(d: np.ndarray, lags: int) -> tuple[float, float]:
    d = np.asarray(d, float)
    n = len(d)
    u = d - d.mean()
    s = u @ u / n
    for lag in range(1, lags + 1):
        s += 2.0 * (1.0 - lag / (lags + 1.0)) * (u[lag:] @ u[:-lag]) / n
    t = d.mean() / np.sqrt(s / n)
    return float(t), float(2.0 * stats.norm.sf(abs(t)))


def evaluate(pred: pd.DataFrame, groups: dict[str, list[str]], lags: int = 10) -> pd.DataFrame:
    rows = []
    pred = pred.assign(
        ll_base=log_loss(pred.y.to_numpy(), pred.p_base.to_numpy()),
        ll_etas=log_loss(pred.y.to_numpy(), pred.p_etas.to_numpy()),
        ll_raw=log_loss(pred.y.to_numpy(), pred.p_raw.to_numpy()),
        br_base=(pred.y - pred.p_base) ** 2,
        br_etas=(pred.y - pred.p_etas) ** 2,
    )
    for model, sub in pred.groupby("model", sort=False):
        for name, members in groups.items():
            g = sub[sub.market.isin(members)]
            if g.empty:
                continue
            daily = g.groupby("date")[["ll_base", "ll_etas", "br_base", "br_etas"]].sum()
            t_ll, p_ll = newey_west_t((daily.ll_base - daily.ll_etas).to_numpy(), lags)
            t_br, p_br = newey_west_t((daily.br_base - daily.br_etas).to_numpy(), lags)
            rows.append(
                {
                    "model": model,
                    "group": name,
                    "markets": g.market.nunique(),
                    "obs": len(g),
                    "hit_rate": g.y.mean(),
                    "p_raw": g.p_raw.mean(),
                    "p_base": g.p_base.mean(),
                    "ll_raw": g.ll_raw.mean(),
                    "ll_base": g.ll_base.mean(),
                    "ll_etas": g.ll_etas.mean(),
                    "ll_gain_pct": 100.0 * (g.ll_base.mean() - g.ll_etas.mean()) / g.ll_base.mean(),
                    "dm_t_logloss": t_ll,
                    "dm_p_logloss": p_ll,
                    "brier_gain_pct": 100.0 * (g.br_base.mean() - g.br_etas.mean()) / g.br_base.mean(),
                    "dm_t_brier": t_br,
                    "dm_p_brier": p_br,
                }
            )
    return pd.DataFrame(rows)


def calibration(pred: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    rows = []
    for model, sub in pred.groupby("model", sort=False):
        sub = sub.assign(bucket=pd.qcut(sub.x.rank(method="first"), bins, labels=False))
        agg = sub.groupby("bucket").agg(x=("x", "mean"), hit=("y", "mean"), p_base=("p_base", "mean"), p_etas=("p_etas", "mean"), obs=("y", "size"))
        agg.insert(0, "model", model)
        rows.append(agg.reset_index())
    return pd.concat(rows, ignore_index=True)
