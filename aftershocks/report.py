from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK = "#1f2933"
MUTED = "#7b8794"
SERIES = ("#2f6fae", "#c2571a", "#3a8f5c", "#8a5fbf", "#b8860b")


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(alpha=0.25, linewidth=0.6)


def plot_profiles(curves: pd.DataFrame, table: pd.DataFrame, path: Path, group: str = "all") -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, side in zip(axes, ("down", "up")):
        sub = curves[(curves.group == group) & (curves.side == side)]
        if sub.empty:
            ax.set_visible(False)
            continue
        lag = sub.lag.to_numpy()
        ex = sub.excess_rate.to_numpy()
        pos = ex > 0
        ax.loglog(lag[pos], ex[pos], "o", ms=3, color=SERIES[0], alpha=0.6, label="excess exceedance rate")
        row = table[(table.group == group) & (table.side == side)].iloc[0]
        ax.set_title(f"{side} main shocks, {group} (n={int(row.main_shocks)}, p={row.p:.2f})", fontsize=10, color=INK)
        ax.set_xlabel("trading days after main shock", fontsize=9)
        _style(ax)
    axes[0].set_ylabel("rate above pre-shock baseline", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_calibration(calib: pd.DataFrame, path: Path) -> None:
    models = list(dict.fromkeys(calib.model))
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, model in zip(axes, models):
        sub = calib[calib.model == model]
        ax.plot(sub.bucket + 1, 100 * sub.hit, "o-", color=INK, label="observed")
        ax.plot(sub.bucket + 1, 100 * sub.p_base, "s--", color=SERIES[0], label="recalibrated baseline")
        ax.plot(sub.bucket + 1, 100 * sub.p_etas, "^-", color=SERIES[1], label="baseline + ETAS excitation")
        ax.set_title(model, fontsize=10, color=INK)
        ax.set_xlabel("decile of ETAS excitation", fontsize=9)
        _style(ax)
    axes[0].set_ylabel("next-day |z| > 2.5 frequency, %", fontsize=9)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_etas_path(etas_table: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    x = pd.to_datetime(etas_table.refit)
    for ax, col, label in zip(axes, ("p", "c", "branching"), ("Omori exponent p", "Omori offset c (days)", "branching ratio")):
        ax.plot(x, etas_table[col], "o-", color=SERIES[0])
        ax.set_title(label, fontsize=10, color=INK)
        _style(ax)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def markdown(df: pd.DataFrame, columns: list[str], digits: int = 3) -> str:
    sub = df[columns]
    head = "| " + " | ".join(columns) + " |"
    sep = "|" + "|".join(["---"] * len(columns)) + "|"
    lines = [head, sep]
    for _, row in sub.iterrows():
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append(f"{v:.{digits}f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_summary(out: Path, aftershocks: pd.DataFrame | None, etas_full: pd.DataFrame | None, etas_table: pd.DataFrame | None, scores: pd.DataFrame | None) -> Path:
    parts = ["# Results\n"]
    if aftershocks is not None:
        parts.append("## Aftershock decay\n")
        cols = [c for c in ["side", "group", "main_shocks", "p", "p_lo", "p_hi", "exp_tau", "dnll_power_minus_exp", "gjr_null_p", "gjr_null_dnll", "gjr_null_share_dnll_below_data", "figarch_null_p", "figarch_null_dnll", "figarch_null_share_dnll_below_data"] if c in aftershocks]
        parts.append(markdown(aftershocks, cols, 2) + "\n")
        cols = [c for c in ["side", "group", "baseline_rate", "excess_day1_20", "gjr_null_excess_day1_20", "gjr_null_share_early_above_data", "figarch_null_excess_day1_20", "figarch_null_share_early_above_data"] if c in aftershocks]
        parts.append(markdown(aftershocks, cols, 4) + "\n")
        cols = [c for c in ["side", "group", "excess_day101_250", "gjr_null_excess_day101_250", "gjr_null_share_late_above_data", "figarch_null_excess_day101_250", "figarch_null_share_late_above_data"] if c in aftershocks]
        parts.append(markdown(aftershocks, cols, 4) + "\n")
    if etas_full is not None:
        parts.append("## Full-sample pooled ETAS\n")
        parts.append(markdown(etas_full, ["group", "markets", "events", "K", "alpha", "c", "p", "branching", "lr_vs_poisson", "ks_poisson", "ks_etas", "ks_etas_pvalue"], 3) + "\n")
    if etas_table is not None:
        parts.append("## Walk-forward ETAS refits\n")
        parts.append(markdown(etas_table, ["refit", "markets", "events", "K", "alpha", "c", "p", "branching", "lr_vs_poisson"], 3) + "\n")
    if scores is not None:
        parts.append("## Out-of-sample exceedance forecasts\n")
        parts.append(markdown(scores, ["model", "group", "markets", "obs", "hit_rate", "p_raw", "ll_base", "ll_etas", "ll_gain_pct", "dm_t_logloss", "brier_gain_pct", "dm_t_brier"], 4) + "\n")
    path = out / "summary.md"
    path.write_text("\n".join(parts))
    return path
