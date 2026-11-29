from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

from .. import models
from ..events import ex_ante_sigma, market_events
from ..omori import fit_decay, shock_profile

NULL_MODELS = ("gjr_t", "jump_split", "arji_split")


def _fit_market(args):
    market, r = args
    return market, models.fit_family(r, models.ORDER)


def fit_all(returns: pd.DataFrame, workers: int = 2, log=print) -> dict:
    jobs = [(c, returns[c].dropna().to_numpy()) for c in returns.columns]
    out = {}
    with ProcessPoolExecutor(workers) as pool:
        for market, fits in pool.map(_fit_market, jobs):
            out[market] = fits
            log(f"fitted {market}")
    return out


def parameter_table(returns: pd.DataFrame, fits: dict, sectors: dict[str, str]) -> pd.DataFrame:
    rows = []
    for c, f in fits.items():
        a = models.full_params("arji_split", f["arji_split"].params)
        path = models.filtered(returns[c].dropna().to_numpy(), f["arji_split"])
        lr = 2.0 * (f["arji_split"].loglik - f["jump_split"].loglik)
        lr_eq = 2.0 * (f["arji_equal"].loglik - f["jump_equal"].loglik)
        rows.append(
            {
                "market": c,
                "sector": sectors[c],
                "obs": f["arji_split"].nobs,
                "pi_bar": a["pi"],
                "pi_rho": a["prho"],
                "pi_gamma": a["pg"],
                "half_life_intensity": models.half_life(a["prho"]),
                "pi_after_jump": (1.0 - a["prho"]) * a["pi"] + (a["prho"] - a["pg"]) * a["pi"] + a["pg"],
                "pi_median": float(np.median(path["pi"])),
                "pi_q99": float(np.quantile(path["pi"], 0.99)),
                "s": a["s"],
                "m": a["m"],
                "rho": a["rho"],
                "aj": a["aj"],
                "alpha": a["alpha"],
                "beta": a["beta"],
                "ll_gjr_t": f["gjr_t"].loglik,
                "ll_jump_split": f["jump_split"].loglik,
                "ll_arji_equal": f["arji_equal"].loglik,
                "ll_arji_split": f["arji_split"].loglik,
                "lr_arji_vs_constant": lr,
                "p_chi2_2df": float(stats.chi2.sf(lr, 2)),
                "lr_arji_vs_constant_one_channel": lr_eq,
                "lr_split_vs_equal_given_arji": 2.0 * (f["arji_split"].loglik - f["arji_equal"].loglik),
                "best_aic": min(f, key=lambda m: f[m].aic),
                "best_bic": min(f, key=lambda m: f[m].bic),
                "regime_like": bool(a["pi"] >= REGIME_PI or models.half_life(a["prho"]) >= REGIME_HALF_LIFE),
            }
        )
    return pd.DataFrame(rows)


REGIME_PI = 0.45
REGIME_HALF_LIFE = 250.0


def critical_value(null: pd.DataFrame, level: float = 0.95, reps: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Bootstrap critical value of the LR null with a 90% percentile interval, resampling markets."""
    x = null.lr_null.to_numpy()
    crit = float(np.quantile(x, level))
    rng = np.random.default_rng(seed)
    by_market = [g.lr_null.to_numpy() for _, g in null.groupby("market")]
    draws = np.empty(reps)
    for b in range(reps):
        pick = rng.integers(0, len(by_market), len(by_market))
        draws[b] = np.quantile(np.concatenate([by_market[i] for i in pick]), level)
    return crit, float(np.quantile(draws, 0.05)), float(np.quantile(draws, 0.95))


def _null_lr(args):
    market, fit, n, seed = args
    x, _ = models.simulate(fit, n, seed)
    const = models.fit(x, "jump_split", warm=fit.params)
    dyn = models.fit(x, "arji_split", warm={**fit.params, "prho": 0.9, "pshare": 0.2}, extra=[{**const.params, "prho": 0.0, "pshare": 0.0}])
    return market, 2.0 * (dyn.loglik - const.loglik)


def bootstrap_lr_null(returns: pd.DataFrame, fits: dict, reps: int = 2, workers: int = 2, seed: int = 101, log=print) -> pd.DataFrame:
    jobs = []
    for k, c in enumerate(returns.columns):
        n = int(returns[c].notna().sum())
        for rep in range(reps):
            jobs.append((c, fits[c]["jump_split"], n, seed + 1000 * rep + k))
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for market, lr in pool.map(_null_lr, jobs):
            rows.append({"market": market, "lr_null": lr})
    log(f"bootstrap null: {len(rows)} draws")
    return pd.DataFrame(rows)


def group_summary(table: pd.DataFrame, groups: dict[str, list[str]], null: pd.DataFrame | None = None) -> pd.DataFrame:
    has_null = null is not None and len(null)
    crit, crit_lo, crit_hi = critical_value(null) if has_null else (float(stats.chi2.isf(0.05, 2)), np.nan, np.nan)
    rows = []
    for name, members in groups.items():
        g = table[table.market.isin(members)]
        if g.empty:
            continue
        lr = g.lr_arji_vs_constant.sum()
        row = {
            "group": name,
            "markets": len(g),
            "median_pi_bar": g.pi_bar.median(),
            "median_pi_after_jump": g.pi_after_jump.median(),
            "median_pi_q99": g.pi_q99.median(),
            "median_half_life_intensity": g.half_life_intensity.median(),
            "lr_arji_vs_constant": lr,
            "bootstrap_critical_95": crit,
            "bootstrap_critical_95_lo": crit_lo,
            "bootstrap_critical_95_hi": crit_hi,
            "markets_lr_above_bootstrap_95": int((g.lr_arji_vs_constant > crit).sum()),
            "markets_lr_above_bootstrap_95_hi": int((g.lr_arji_vs_constant > crit_hi).sum()) if has_null else np.nan,
            "markets_regime_like": int(g.regime_like.sum()),
            "median_half_life_intensity_excl_regime": float(g.loc[~g.regime_like, "half_life_intensity"].median()) if (~g.regime_like).any() else np.nan,
            "lr_arji_vs_constant_one_channel": g.lr_arji_vs_constant_one_channel.sum(),
            "lr_split_vs_equal_given_arji": g.lr_split_vs_equal_given_arji.sum(),
            "dll_arji_split_vs_gjr_t": float((g.ll_arji_split - g.ll_gjr_t).sum()),
            "markets_best_bic_arji_split": int((g.best_bic == "arji_split").sum()),
            "markets_best_bic_jump_split": int((g.best_bic == "jump_split").sum()),
            "markets_best_bic_gjr_t": int((g.best_bic == "gjr_t").sum()),
        }
        if has_null:
            nm = null[null.market.isin(members)]
            row["lr_null_sum_mean"] = float(nm.groupby("market").lr_null.mean().sum())
        rows.append(row)
    return pd.DataFrame(rows)


def clustering_ratio(series: list[np.ndarray], k: float = 3.0, window: int = 5) -> float:
    hits_after = 0.0
    n_events = 0
    total = 0
    count = 0
    for r in series:
        s = pd.Series(r)
        z = (s / ex_ante_sigma(s)).to_numpy()
        ext = np.isfinite(z) & (np.abs(z) > k)
        idx = np.where(ext)[0]
        idx = idx[idx + window < len(z)]
        for i in idx:
            hits_after += ext[i + 1 : i + 1 + window].mean()
        n_events += len(idx)
        total += ext[np.isfinite(z)].sum()
        count += np.isfinite(z).sum()
    if n_events == 0 or total == 0:
        return float("nan")
    return float((hits_after / n_events) / (total / count))


def _profile_stats(series: list[pd.Series], side: str) -> tuple[float, float, float, int]:
    prof = shock_profile([market_events(s, str(k)) for k, s in enumerate(series)], side=side)
    if prof.n_shocks < 5:
        return np.nan, np.nan, np.nan, prof.n_shocks
    return float(prof.excess_rate[:20].mean()), float(prof.excess_rate[100:].mean()), fit_decay(prof).delta_nll, prof.n_shocks


def simulation_checks(returns: pd.DataFrame, fits: dict, groups: dict[str, list[str]], n_null: int = 40, seed: int = 11, log=print) -> pd.DataFrame:
    index = {c: returns[c].dropna().index for c in returns.columns}
    panels = {m: [] for m in NULL_MODELS}
    for m in NULL_MODELS:
        for rep in range(n_null):
            panels[m].append({c: models.simulate(fits[c][m], len(index[c]), seed + 1000 * rep + k)[0] for k, c in enumerate(returns.columns)})
        log(f"simulated {n_null} panels from {m}")
    rows = []
    for name, members in groups.items():
        data_series = [returns[c].dropna() for c in members]
        row = {"group": name, "markets": len(members)}
        for k in (3.0, 4.0):
            row[f"cluster_{k:.0f}sd_data"] = clustering_ratio([s.to_numpy() for s in data_series], k)
            for m in NULL_MODELS:
                vals = np.array([clustering_ratio([p[c] for c in members], k) for p in panels[m]])
                row[f"cluster_{k:.0f}sd_{m}"] = float(np.nanmedian(vals))
                row[f"cluster_{k:.0f}sd_{m}_share_ge_data"] = float(np.nanmean(vals >= row[f"cluster_{k:.0f}sd_data"]))
        for side in ("down", "up"):
            early, late, dnll, shocks = _profile_stats(data_series, side)
            row[f"{side}_shocks"] = shocks
            row[f"{side}_early_data"] = early
            row[f"{side}_late_data"] = late
            for m in NULL_MODELS:
                sims = np.array([_profile_stats([pd.Series(p[c], index=index[c]) for c in members], side)[:3] for p in panels[m]])
                row[f"{side}_early_{m}"] = float(np.nanmedian(sims[:, 0]))
                row[f"{side}_late_{m}"] = float(np.nanmedian(sims[:, 1]))
        rows.append(row)
        log(f"{name}: clustering 3sd data {row['cluster_3sd_data']:.2f}, " + ", ".join(f"{m} {row[f'cluster_3sd_{m}']:.2f}" for m in NULL_MODELS))
    return pd.DataFrame(rows)
