from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import models
from ..events import ex_ante_sigma
from ..stats import newey_west_t, qlike, refit_dates

MODELS = ("gjr_t", "jump_split", "arji_equal", "arji_split")


@dataclass(frozen=True)
class Settings:
    first_test: str = "1995-01-01"
    refit_years: int = 2
    min_train: int = 1500
    hac_lags: int = 10
    tail_k: float = 3.0
    models: tuple = MODELS
    workers: int = 2


def _market_path(args):
    market, r, dates, cfg = args
    idx = r.index
    x = r.to_numpy()
    threshold = (cfg.tail_k * ex_ante_sigma(r)).to_numpy()
    warm = {}
    frames = []
    params = []
    for b, T in enumerate(dates):
        end = dates[b + 1] if b + 1 < len(dates) else idx[-1] + pd.Timedelta(days=1)
        cut = int((idx < T).sum())
        stop = int((idx < end).sum())
        if cut < cfg.min_train or stop <= cut:
            continue
        block = {"date": idx[cut:stop], "market": market, "r": x[cut:stop], "y_tail": (np.abs(x[cut:stop]) > threshold[cut:stop]).astype(float), "threshold": threshold[cut:stop]}
        fam = models.fit_family(x[:cut], cfg.models, warm)
        warm = {m: f.params for m, f in fam.items()}
        for m in cfg.models:
            f = fam[m]
            path = models.filtered(x[:stop], f)
            block[f"ll_{m}"] = path["ll"][cut:stop]
            block[f"var_{m}"] = path["var"][cut:stop]
            block[f"mu_{m}"] = f.params["mu"] / models.SCALE
            thr = np.where(np.isfinite(threshold[:stop]), threshold[:stop], 1.0)
            block[f"tail_{m}"] = models.tail_probability(f, path, thr)[cut:stop]
            if m in models.DYNAMIC:
                block[f"pi_{m}"] = path["pi"][cut:stop]
            params.append({"market": market, "refit": T.date(), "model": m, **f.params})
        frames.append(pd.DataFrame(block))
    return market, (pd.concat(frames, ignore_index=True) if frames else None), params


def walk_forward(returns: pd.DataFrame, cfg: Settings = Settings(), log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = refit_dates(returns.index, cfg.first_test, cfg.refit_years)
    jobs = [(c, returns[c].dropna(), dates, cfg) for c in returns.columns]
    frames, params = [], []
    with ProcessPoolExecutor(cfg.workers) as pool:
        for market, frame, prm in pool.map(_market_path, jobs):
            if frame is not None:
                frames.append(frame)
            params += prm
            log(f"walk-forward {market}")
    return pd.concat(frames, ignore_index=True), pd.DataFrame(params)


def tail_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _demeaned(pred: pd.DataFrame, m: str) -> np.ndarray:
    """Return minus the model's own mean, so QLIKE scores the variance the model forecasts."""
    mu = pred[f"mu_{m}"].to_numpy() if f"mu_{m}" in pred else 0.0
    return pred.r.to_numpy() - mu


def evaluate(pred: pd.DataFrame, groups: dict[str, list[str]], names=MODELS, reference: str = "arji_split", lags: int = 10) -> pd.DataFrame:
    pred = pred.copy()
    for m in names:
        pred[f"ql_{m}"] = qlike(_demeaned(pred, m), pred[f"var_{m}"].to_numpy())
        pred[f"tl_{m}"] = np.where(np.isfinite(pred.threshold), tail_loss(pred.y_tail.to_numpy(), pred[f"tail_{m}"].to_numpy()), np.nan)
    rows = []
    for gname, members in groups.items():
        g = pred[pred.market.isin(members)]
        if g.empty:
            continue
        daily = g.groupby("date")[[f"{k}_{m}" for k in ("ll", "ql", "tl") for m in names]].sum()
        for m in names:
            row = {
                "group": gname,
                "model": m,
                "markets": g.market.nunique(),
                "obs": len(g),
                "log_score": g[f"ll_{m}"].mean(),
                "qlike": g[f"ql_{m}"].mean(),
                "tail_rate": g.y_tail[np.isfinite(g.threshold)].mean(),
                "tail_prob": g[f"tail_{m}"][np.isfinite(g.threshold)].mean(),
                "tail_log_loss": g[f"tl_{m}"].mean(),
            }
            if m != reference:
                row["dm_t_log_score"] = newey_west_t((daily[f"ll_{reference}"] - daily[f"ll_{m}"]).to_numpy(), lags)[0]
                row["dm_t_qlike"] = newey_west_t((daily[f"ql_{m}"] - daily[f"ql_{reference}"]).to_numpy(), lags)[0]
                row["dm_t_tail"] = newey_west_t((daily[f"tl_{m}"] - daily[f"tl_{reference}"]).to_numpy(), lags)[0]
            rows.append(row)
    return pd.DataFrame(rows)


def after_large_moves(pred: pd.DataFrame, names=MODELS, k: float = 4.0, window: int = 20) -> pd.DataFrame:
    rows = []
    for market, g in pred.groupby("market", sort=False):
        g = g.reset_index(drop=True)
        z = g.r / np.sqrt(g["var_gjr_t"])
        hit = np.where(np.abs(z) > k)[0]
        mask = np.zeros(len(g), bool)
        for i in hit:
            mask[i + 1 : i + 1 + window] = True
        g = g.assign(after=mask)
        rows.append(g)
    allp = pd.concat(rows, ignore_index=True)
    out = []
    for flag, g in allp.groupby("after"):
        for m in names:
            ok = np.isfinite(g.threshold)
            out.append(
                {
                    "after_large_move": bool(flag),
                    "model": m,
                    "obs": len(g),
                    "log_score": g[f"ll_{m}"].mean(),
                    "qlike": qlike(_demeaned(g, m), g[f"var_{m}"].to_numpy()).mean(),
                    "tail_rate": g.y_tail[ok].mean(),
                    "tail_prob": g[f"tail_{m}"][ok].mean(),
                    "tail_log_loss": tail_loss(g.y_tail[ok].to_numpy(), g[f"tail_{m}"][ok].to_numpy()).mean(),
                }
            )
    return pd.DataFrame(out)
