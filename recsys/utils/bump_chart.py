"""Bump charts: how items move between rankings.

A bump chart has one column per ranking (for example, one per weight setting)
and one line per item, joining its rank in each column. The rank is printed
inside the marker, so the chart needs no y axis. A few items, the biggest
movers by default, are drawn in color; the rest stay gray, which keeps the
chart readable in grayscale print.

Usage
-----
from recsys.utils.bump_chart import bump_chart, short_title
fig, ax = bump_chart(
    {"The Matrix (1999)": [6, 1, 1], "Alien (1979)": [1, 2, 4]},
    columns=["Similarity", "Blend", "Popularity"],
    top_k=5,
)
"""

from __future__ import annotations

import re

import matplotlib.pyplot as plt
import numpy as np

# Categorical slots, in fixed order (validated for colour-vision deficiency).
HIGHLIGHT_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
CONTEXT_COLOR = "#b5b5b5"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
CUTOFF_FILL = "#f3f3f3"

_ARTICLE = re.compile(r"^(.*), (The|A|An|L'|La|Le|Les|Il|Das|Der|Die|El)(\s*\(.*)?$")


def short_title(title: str) -> str:
    """Make a MovieLens title readable in a figure.

    "Matrix, The (1999)" -> "The Matrix (1999)"
    "Raiders of the Lost Ark (Indiana Jones and the ...) (1981)"
        -> "Raiders of the Lost Ark (1981)"
    """
    match = re.match(r"^(.*?)\s*\((\d{4})\)\s*$", title)
    name, year = (match.group(1), match.group(2)) if match else (title, None)
    name = re.sub(r"\s*\([^()]*\)", "", name).strip()  # alternate titles, a.k.a.
    article = _ARTICLE.match(name)
    if article:
        name = f"{article.group(2)} {article.group(1)}".replace("' ", "'")
    return f"{name} ({year})" if year else name


def _s_curve(x0, y0, x1, y1, n=40):
    t = np.linspace(0, 1, n)
    ease = 3 * t**2 - 2 * t**3
    return x0 + (x1 - x0) * t, y0 + (y1 - y0) * ease


def bump_chart(rankings: dict[str, list[int | None]], columns: list[str],
               top_k: int | None = None, highlight: list[str] | None = None,
               n_highlight: int = 4, absent_note: str | None = None,
               ax=None, width: float = 11.0):
    """Draw a bump chart.

    rankings     label -> one rank per column (1 = best); None where the item
                 is absent from that ranking.
    columns      the column labels, left to right.
    top_k        draw a cutoff under rank top_k; ranks below it are shaded.
    highlight    labels to draw in color; by default the n_highlight items
                 whose rank changes most between the first and last column.
    absent_note  appended to an end label when the item is missing from the
                 other end, for example "filtered out".
    """
    n_cols = len(columns)
    max_rank = max(r for ranks in rankings.values() for r in ranks if r is not None)

    if highlight is None:
        def movement(label):
            ranks = rankings[label]
            first, last = ranks[0], ranks[-1]
            if first is None or last is None:
                return -1
            return abs(first - last)
        movers = sorted(rankings, key=movement, reverse=True)
        highlight = [m for m in movers if movement(m) > 0][:n_highlight]
    colors = {label: HIGHLIGHT_COLORS[i % len(HIGHLIGHT_COLORS)]
              for i, label in enumerate(highlight)}

    if ax is None:
        fig, ax = plt.subplots(figsize=(width, 0.42 * max_rank + 0.9))
    else:
        fig = ax.figure

    xs = np.arange(n_cols, dtype=float)

    if top_k is not None and top_k < max_rank:
        ax.axhspan(top_k + 0.5, max_rank + 0.6, color=CUTOFF_FILL, zorder=0, lw=0)
        ax.axhline(top_k + 0.5, color=TEXT_SECONDARY, lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.annotate(f"top {top_k}", (xs[-1], top_k + 0.5), xytext=(14, 0),
                    textcoords="offset points", ha="left", va="center",
                    fontsize=8, color=TEXT_SECONDARY, style="italic")

    # Context lines first, highlighted lines on top.
    order = [label for label in rankings if label not in colors] + list(colors)
    for label in order:
        ranks = rankings[label]
        color = colors.get(label, CONTEXT_COLOR)
        is_hl = label in colors
        z = 4 if is_hl else 3
        for i in range(n_cols - 1):
            if ranks[i] is None or ranks[i + 1] is None:
                continue
            cx, cy = _s_curve(xs[i], ranks[i], xs[i + 1], ranks[i + 1])
            # A white casing keeps crossing lines apart.
            ax.plot(cx, cy, color="white", lw=5 if is_hl else 4,
                    solid_capstyle="round", zorder=z)
            ax.plot(cx, cy, color=color, lw=2.6 if is_hl else 1.8,
                    solid_capstyle="round", zorder=z)
        for i, rank in enumerate(ranks):
            if rank is None:
                continue
            ax.plot(xs[i], rank, "o", ms=17, color=color, mec="white", mew=2, zorder=z + 1,
                    clip_on=False)
            ax.text(xs[i], rank, str(rank), ha="center", va="center", fontsize=8,
                    fontweight="bold", color="white" if is_hl else TEXT_PRIMARY,
                    zorder=z + 2, clip_on=False)

        # Direct labels at both ends, in text ink (the marker carries the color).
        present = [i for i, r in enumerate(ranks) if r is not None]
        ends = {present[0]: "right", present[-1]: "left"}
        if n_cols > 1 and present[0] == present[-1]:
            ends = {present[0]: "right" if present[0] < n_cols - 1 else "left"}
        for i, ha in ends.items():
            if i not in (0, n_cols - 1):
                continue
            text = label
            if absent_note and len(present) < n_cols:
                text = f"{label} ({absent_note})"
            ax.annotate(
                text, (xs[i], ranks[i]),
                xytext=(-14 if ha == "right" else 14, 0), textcoords="offset points",
                ha=ha, va="center", fontsize=9,
                color=TEXT_PRIMARY if is_hl else TEXT_SECONDARY,
                fontweight="bold" if is_hl else "normal",
                style="italic" if (absent_note and len(present) < n_cols) else "normal",
            )

    ax.set_xlim(xs[0] - 0.08, xs[-1] + 0.08)
    ax.set_ylim(max_rank + 0.6, 0.4)
    ax.set_xticks(xs)
    ax.set_xticklabels(columns, fontsize=9, color=TEXT_PRIMARY)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=10)
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    # The end labels sit outside the axes; save with bbox_inches="tight" so
    # they are kept. (tight_layout would squeeze the axes to make room.)
    fig.subplots_adjust(left=0.36, right=0.64, top=0.9, bottom=0.02)
    return fig, ax
