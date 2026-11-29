from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

from .. import models
from ..events import main_shocks, market_events
from ..omori import fit_decay, shock_profile

IN_SAMPLE_MODELS = ("gjr_n", "gjr_t", "jump_equal", "jump_split", "jump_none")
NULL_MODELS = ("gjr_t", "jump_equal", "jump_split")


def _fit_market(args):
    market, r = args
    return market, models.fit_family(r, IN_SAMPLE_MODELS)


def fit_all(returns: pd.DataFrame, workers: int = 2, log=print) -> dict:
    jobs = [(c, returns[c].dropna().to_numpy()) for c in returns.columns]
    out = {}
    with ProcessPoolExecutor(workers) as pool:
        for market, fits in pool.map(_fit_market, jobs):
            out[market] = fits
            log(f"fitted {market}")
    return out


def half_life(x: float) -> float:
    return math.log(0.5) / math.log(x) if 0.0 < x < 1.0 else float("inf")


def parameter_table(returns: pd.DataFrame, fits: dict, sectors: dict[str, str], k_main: float = 4.0) -> pd.DataFrame:
    rows = []
    for c, f in fits.items():
        split, equal, none = f["jump_split"], f["jump_equal"], f["jump_none"]
        p = models.full_params("jump_split", split.params)
        lr = 2.0 * (split.loglik - equal.loglik)
        r = returns[c].dropna()
        ev = market_events(r, c)
        shocks = np.concatenate([main_shocks(ev, k_main, 0, 0, side) for side in ("down", "up")])
        w = models.filtered(r.to_numpy(), split)["w"]
        rows.append(
            {
                "market": c,
                "sector": sectors[c],
                "obs": split.nobs,
                "pi": p["pi"],
                "m": p["m"],
                "s": p["s"],
                "alpha": p["alpha"],
                "gamma": p["gamma"],
                "beta": p["beta"],
                "rho": p["rho"],
                "aj": p["aj"],
                "gj": p["gj"],
                "half_life_diffusion": half_life(models.feedback_matrix(p)[0, 0]),
                "half_life_jump": half_life(p["rho"]),
                "nu_gjr_t": f["gjr_t"].params["nu"],
                "ll_gjr_n": f["gjr_n"].loglik,
                "ll_gjr_t": f["gjr_t"].loglik,
                "ll_jump_equal": equal.loglik,
                "ll_jump_split": split.loglik,
                "ll_jump_none": none.loglik,
                "lr_split_vs_equal": lr,
                "p_split_vs_equal": float(stats.chi2.sf(lr, 3)),
                "lr_split_vs_none": 2.0 * (split.loglik - none.loglik),
                "best_aic": min(f, key=lambda m: f[m].aic),
                "best_bic": min(f, key=lambda m: f[m].bic),
                "share_main_shocks_jump": float(np.mean(w[shocks] > 0.5)) if len(shocks) else np.nan,
                "impulse5_day1_split": float(models.impulse(split, 5.0)[0]),
                "impulse5_day20_split": float(models.impulse(split, 5.0)[19]),
                "impulse5_day1_equal": float(models.impulse(equal, 5.0)[0]),
                "impulse5_day20_equal": float(models.impulse(equal, 5.0)[19]),
                "impulse5_day1_gjr_t": float(models.impulse(f["gjr_t"], 5.0)[0]),
                "impulse5_day20_gjr_t": float(models.impulse(f["gjr_t"], 5.0)[19]),
            }
        )
    return pd.DataFrame(rows)


def group_summary(table: pd.DataFrame, groups: dict[str, list[str]]) -> pd.DataFrame:
    rows = []
    for name, members in groups.items():
        g = table[table.market.isin(members)]
        if g.empty:
            continue
        lr = g.lr_split_vs_equal.sum()
        rows.append(
            {
                "group": name,
                "markets": len(g),
                "median_pi": g.pi.median(),
                "median_s": g.s.median(),
                "median_alpha": g.alpha.median(),
                "median_aj_over_alpha": float(np.median((g.aj + 0.5 * g.gj) / (g.alpha + 0.5 * g.gamma).clip(lower=1e-4))),
                "median_half_life_diffusion": g.half_life_diffusion.median(),
                "median_half_life_jump": g.half_life_jump.median(),
                "lr_split_vs_equal": lr,
                "p_split_vs_equal": float(stats.chi2.sf(lr, 3 * len(g))),
                "markets_split_better_5pct": int((g.p_split_vs_equal < 0.05).sum()),
                "dll_split_vs_gjr_t": float((g.ll_jump_split - g.ll_gjr_t).sum()),
                "markets_best_bic_split": int((g.best_bic == "jump_split").sum()),
                "median_share_main_shocks_jump": g.share_main_shocks_jump.median(),
            }
        )
    return pd.DataFrame(rows)


def _panel_profile(panel: dict[str, np.ndarray], index: dict[str, pd.DatetimeIndex], members, side):
    evs = [market_events(pd.Series(panel[c], index=index[c]), c) for c in members]
    return shock_profile(evs, side=side)


def _summary(prof) -> tuple[float, float, float]:
    fit = fit_decay(prof)
    return float(prof.excess_rate[:20].mean()), float(prof.excess_rate[100:].mean()), fit.delta_nll


def aftershock_comparison(returns: pd.DataFrame, fits: dict, groups: dict[str, list[str]], n_null: int = 40, seed: int = 11, log=print) -> pd.DataFrame:
    index = {c: returns[c].dropna().index for c in returns.columns}
    panels = {m: [] for m in NULL_MODELS}
    for m in NULL_MODELS:
        for rep in range(n_null):
            panels[m].append({c: models.simulate(fits[c][m], len(index[c]), seed + 1000 * rep + k)[0] for k, c in enumerate(returns.columns)})
        log(f"simulated {n_null} panels from {m}")
    rows = []
    for side in ("down", "up"):
        for name, members in groups.items():
            evs = [market_events(returns[c].dropna(), c) for c in members]
            prof = shock_profile(evs, side=side)
            if prof.n_shocks < 15:
                continue
            early, late, dnll = _summary(prof)
            row = {"side": side, "group": name, "main_shocks": prof.n_shocks, "early": early, "late": late, "dnll": dnll}
            for m in NULL_MODELS:
                sims = np.array([_summary(_panel_profile(p, index, members, side)) for p in panels[m]])
                row[f"{m}_early"] = float(np.median(sims[:, 0]))
                row[f"{m}_early_share_le_data"] = float(np.mean(sims[:, 0] <= early))
                row[f"{m}_late"] = float(np.median(sims[:, 1]))
                row[f"{m}_late_share_le_data"] = float(np.mean(sims[:, 1] <= late))
                row[f"{m}_dnll"] = float(np.median(sims[:, 2]))
            rows.append(row)
            log(f"{side} {name}: data early {early:.3f}, " + ", ".join(f"{m} {row[f'{m}_early']:.3f}" for m in NULL_MODELS))
    return pd.DataFrame(rows)
