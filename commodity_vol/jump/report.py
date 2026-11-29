from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import models
from ..plotting import INK, style

COLORS = {"data": "#1f2933", "gjr_t": "#2f6fae", "jump_equal": "#8a5fbf", "jump_split": "#c2571a"}
LABELS = {"data": "data", "gjr_t": "GJR-t", "jump_equal": "jump GJR, one channel", "jump_split": "jump GJR, split channels"}


def plot_impulse(fits: dict, path: Path, k: float = 5.0, horizon: int = 60) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    lags = np.arange(1, horizon + 1)
    for m in ("gjr_t", "jump_equal", "jump_split"):
        paths = np.array([models.impulse(f[m], k, horizon) for f in fits.values()])
        axes[0].plot(lags, 100 * np.median(paths, axis=0), color=COLORS[m], label=LABELS[m], lw=2)
    axes[0].set_xlabel("days after the shock", fontsize=9)
    axes[0].set_ylabel("rise in conditional variance, % (median market)", fontsize=9)
    axes[0].set_title(f"variance response to a {k:.0f}-sigma drop", fontsize=10, color=INK)
    axes[0].legend(fontsize=8, frameon=False)
    z = np.linspace(0, 8, 161)
    probs = np.array([models.jump_probability(f["jump_split"], z) for f in fits.values()])
    axes[1].fill_between(z, np.quantile(probs, 0.1, axis=0), np.quantile(probs, 0.9, axis=0), color=COLORS["jump_split"], alpha=0.2, lw=0)
    axes[1].plot(z, np.median(probs, axis=0), color=COLORS["jump_split"], lw=2)
    axes[1].set_xlabel("|move| in conditional standard deviations", fontsize=9)
    axes[1].set_ylabel("posterior jump probability", fontsize=9)
    axes[1].set_title("which moves are classified as jumps (median, 10-90%)", fontsize=10, color=INK)
    for ax in axes:
        style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_aftershocks(comp: pd.DataFrame, path: Path, group: str = "all") -> None:
    sub = comp[comp.group == group]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=False)
    for ax, (col, title) in zip(axes, (("early", "excess rate, days 1-20"), ("late", "excess rate, days 101-250"))):
        x = np.arange(len(sub))
        width = 0.2
        for j, m in enumerate(("data", "gjr_t", "jump_equal", "jump_split")):
            vals = sub[col] if m == "data" else sub[f"{m}_{col}"]
            ax.bar(x + (j - 1.5) * width, vals, width, color=COLORS[m], label=LABELS[m])
        ax.set_xticks(x, [f"{s} shocks" for s in sub.side])
        ax.set_title(title, fontsize=10, color=INK)
        style(ax)
    axes[0].set_ylabel("rate of 2-sigma days above pre-shock rate", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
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
    def read(name):
        p = out / name
        return pd.read_csv(p) if p.exists() else None

    parts = ["# Results\n"]
    groups = read("group_summary.csv")
    if groups is not None:
        parts += ["## In-sample fits\n", markdown(groups, list(groups.columns), 3) + "\n"]
    params = read("parameters.csv")
    if params is not None:
        cols = ["market", "pi", "s", "m", "alpha", "beta", "rho", "aj", "gj", "half_life_jump", "lr_split_vs_equal", "p_split_vs_equal", "best_bic", "share_main_shocks_jump"]
        parts += ["## Per market\n", markdown(params, cols, 3) + "\n"]
    comp = read("aftershock_comparison.csv")
    if comp is not None:
        parts += ["## Aftershocks: data vs simulated models\n", markdown(comp, list(comp.columns), 3) + "\n"]
    scores = read("forecast_scores.csv")
    if scores is not None:
        parts += ["## Out-of-sample\n", markdown(scores, list(scores.columns), 4) + "\n"]
    after = read("after_large_moves.csv")
    if after is not None:
        parts += ["## Out-of-sample after large moves\n", markdown(after, list(after.columns), 4) + "\n"]
    path = out / "summary.md"
    path.write_text("\n".join(parts))
    return path
