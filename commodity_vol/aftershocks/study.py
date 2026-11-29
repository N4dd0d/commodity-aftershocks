from __future__ import annotations

import numpy as np
import pandas as pd

from ..events import market_events
from ..omori import calendar_bootstrap, fit_decay, shock_profile
from . import etas, volatility
from .forecast import etas_events


def _events(returns: pd.DataFrame, members: list[str]):
    return [market_events(returns[c].dropna(), c) for c in members]


def _sim_events(sim: dict[str, np.ndarray], index: dict[str, pd.DatetimeIndex], members: list[str]):
    return [market_events(pd.Series(sim[c], index=index[c]), c) for c in members]


def aftershock_table(
    returns: pd.DataFrame,
    groups: dict[str, list[str]],
    sides: tuple[str, ...] = ("down", "up"),
    n_boot: int = 300,
    n_null: int = 40,
    null_models: tuple[str, ...] = ("gjr", "figarch"),
    seed: int = 7,
    log=print,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    index = {c: returns[c].dropna().index for c in returns.columns}
    params = {(m, c): volatility.fit(returns[c].dropna().to_numpy(), m) for m in null_models for c in returns.columns}
    log("null models fitted")
    sims = {m: [] for m in null_models}
    for m in null_models:
        for rep in range(n_null):
            sims[m].append({c: volatility.simulate(params[(m, c)], len(index[c]), m, seed + 1000 * rep + k) for k, c in enumerate(returns.columns)})
        log(f"{m}: {n_null} simulated panels")
    rows = []
    curves = []
    for side in sides:
        for name, members in groups.items():
            prof = shock_profile(_events(returns, members), side=side)
            if prof.n_shocks < 15:
                continue
            fit = fit_decay(prof)
            boot = calendar_bootstrap(prof, n_boot, seed)
            row = {
                "side": side,
                "group": name,
                "markets": len(members),
                "main_shocks": prof.n_shocks,
                "baseline_rate": prof.baseline,
                "excess_day1_20": float(prof.excess_rate[:20].mean()),
                "excess_day101_250": float(prof.excess_rate[100:].mean()),
                "p": fit.p,
                "p_lo": float(np.quantile(boot[:, 0], 0.05)),
                "p_hi": float(np.quantile(boot[:, 0], 0.95)),
                "c": fit.c,
                "exp_tau": fit.tau,
                "dnll_power_minus_exp": fit.delta_nll,
                "daic_power_minus_exp": fit.delta_aic,
                "share_boot_power_better": float(np.mean(boot[:, 1] < 0)),
            }
            for m in null_models:
                ps, ds, late, early = [], [], [], []
                for panel in sims[m]:
                    sp = shock_profile(_sim_events(panel, index, members), side=side)
                    if sp.n_shocks < 5:
                        continue
                    f = fit_decay(sp)
                    ps.append(f.p)
                    ds.append(f.delta_nll)
                    late.append(float(sp.excess_rate[100:].mean()))
                    early.append(float(sp.excess_rate[:20].mean()))
                ps, ds, late, early = np.array(ps), np.array(ds), np.array(late), np.array(early)
                row[f"{m}_null_p"] = float(np.median(ps)) if len(ps) else np.nan
                row[f"{m}_null_dnll"] = float(np.median(ds)) if len(ds) else np.nan
                row[f"{m}_null_share_dnll_below_data"] = float(np.mean(ds <= fit.delta_nll)) if len(ds) else np.nan
                row[f"{m}_null_excess_day1_20"] = float(np.median(early)) if len(early) else np.nan
                row[f"{m}_null_share_early_above_data"] = float(np.mean(early >= row["excess_day1_20"])) if len(early) else np.nan
                row[f"{m}_null_excess_day101_250"] = float(np.median(late)) if len(late) else np.nan
                row[f"{m}_null_share_late_above_data"] = float(np.mean(late >= row["excess_day101_250"])) if len(late) else np.nan
            rows.append(row)
            curves.append(pd.DataFrame({"side": side, "group": name, "lag": prof.lags, "excess_rate": prof.excess_rate, "baseline": prof.baseline}))
            log(f"{side} {name}: shocks={prof.n_shocks} p={fit.p:.2f} dNLL={fit.delta_nll:+.1f}")
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def etas_table(returns: pd.DataFrame, groups: dict[str, list[str]], com: float = 250.0, threshold: float = 3.0, log=print) -> pd.DataFrame:
    rows = []
    for name, members in groups.items():
        sets = []
        for c in members:
            s = returns[c].dropna()
            t, m = etas_events(s, com, threshold)
            sets.append(etas.EventSet(c, t, m, float(len(s))))
        prm, nll = etas.fit(sets)
        marks = np.concatenate([s.marks for s in sets])
        gaps = etas.rescaled_gaps(sets, prm)
        ks, ks_p = etas.ks_exponential(gaps)
        poisson_gaps = np.concatenate([np.diff(s.times) * len(s.times) / s.horizon for s in sets if len(s.times) > 1])
        ks0, _ = etas.ks_exponential(poisson_gaps)
        rows.append(
            {
                "group": name,
                "markets": len(members),
                "events": len(marks),
                "K": prm.K,
                "alpha": prm.alpha,
                "c": prm.c,
                "p": prm.p,
                "branching": prm.branching_ratio(marks),
                "lr_vs_poisson": 2.0 * (etas.poisson_nll(sets) - nll),
                "ks_poisson": ks0,
                "ks_etas": ks,
                "ks_etas_pvalue": ks_p,
            }
        )
        log(f"etas {name}: p={prm.p:.2f} c={prm.c:.1f} n={rows[-1]['branching']:.2f} KS {ks0:.3f} -> {ks:.3f}")
    return pd.DataFrame(rows)
