from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import models
from ..data import MARKETS
from ..plotting import INK, MUTED, style

COLORS = {"data": "#1f2933", "gjr_t": "#2f6fae", "jump_split": "#8a5fbf", "arji_split": "#c2571a"}
LABELS = {"data": "data", "gjr_t": "GJR-t", "jump_split": "jump GJR, constant probability", "arji_split": "jump GJR, self-exciting probability"}


def plot_intensity(returns: pd.DataFrame, fits: dict, path: Path, market: str = "CL1 Comdty", start: str = "2005-01-01", end: str = "2012-12-31") -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
    if market in fits:
        r = returns[market].dropna()
        f = models.filtered(r.to_numpy(), fits[market]["arji_split"])
        s = pd.Series(f["pi"], index=r.index).loc[start:end]
        ax = axes[0]
        ax.plot(s.index, s.values, color=COLORS["arji_split"], lw=1.2)
        ax.axhline(models.full_params("arji_split", fits[market]["arji_split"].params)["pi"], color=MUTED, lw=1, ls="--")
        ax.set_title(f"filtered jump probability, {models_name(market)} {start[:4]}-{end[:4]}", fontsize=10, color=INK)
        ax.set_ylabel("probability of a jump tomorrow", fontsize=9)
        style(ax)
    lags = np.arange(1, 41)
    resp = np.array([models.intensity_response(f["arji_split"], 40) for f in fits.values()])
    base = np.array([models.full_params("arji_split", f["arji_split"].params)["pi"] for f in fits.values()])
    rel = resp / base[:, None]
    ax = axes[1]
    ax.fill_between(lags, 100 * np.quantile(rel, 0.25, axis=0), 100 * np.quantile(rel, 0.75, axis=0), color=COLORS["arji_split"], alpha=0.2, lw=0)
    ax.plot(lags, 100 * np.median(rel, axis=0), color=COLORS["arji_split"], lw=2)
    ax.set_title("rise in jump probability after a jump (median, IQR)", fontsize=10, color=INK)
    ax.set_xlabel("days after the jump", fontsize=9)
    ax.set_ylabel("% above long-run probability", fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def models_name(market: str) -> str:
    return MARKETS.get(market, (market,))[0]


def plot_checks(checks: pd.DataFrame, path: Path, group: str = "all") -> None:
    row = checks[checks.group == group].iloc[0]
    panels = [
        ("clustering of 3-sigma days", [row[f"cluster_3sd_{m}"] if m != "data" else row["cluster_3sd_data"] for m in COLORS], "ratio to unconditional rate"),
        ("clustering of 4-sigma days", [row[f"cluster_4sd_{m}"] if m != "data" else row["cluster_4sd_data"] for m in COLORS], "ratio to unconditional rate"),
        ("aftershocks, days 1-20 after a 4-sigma drop", [row[f"down_early_{m}"] for m in COLORS], "excess rate of 2-sigma days"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
    for ax, (title, vals, ylabel) in zip(axes, panels):
        ax.bar(range(len(vals)), vals, color=[COLORS[m] for m in COLORS])
        ax.set_xticks(range(len(vals)), ["" for _ in vals])
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_ylabel(ylabel, fontsize=9)
        style(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[m]) for m in COLORS]
    fig.legend(handles, [LABELS[m] for m in COLORS], loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def markdown(df: pd.DataFrame, columns: list[str], digits: int = 3) -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in df[columns].iterrows():
        cells = [f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_summary(out: Path) -> Path:
    parts = ["# Results\n"]
    for name, title, digits in (
        ("group_summary.csv", "In-sample fits", 3),
        ("parameters.csv", "Per market", 3),
        ("simulation_checks.csv", "Simulated clustering and aftershocks", 3),
        ("forecast_scores.csv", "Out-of-sample", 4),
        ("after_large_moves.csv", "Out-of-sample after large moves", 4),
    ):
        p = out / name
        if p.exists():
            df = pd.read_csv(p)
            parts += [f"## {title}\n", markdown(df, list(df.columns), digits) + "\n"]
    path = out / "summary.md"
    path.write_text("\n".join(parts))
    return path
