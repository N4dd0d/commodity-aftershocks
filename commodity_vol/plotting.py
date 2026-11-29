"""Plot style shared by the three studies."""

from __future__ import annotations

INK = "#1f2933"
MUTED = "#7b8794"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(alpha=0.25, linewidth=0.6)
