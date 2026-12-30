"""Publication style of the ramanchada2 plots.

Importing ramanchada2 does not change the matplotlib settings. Figures created by
ramanchada2 (``plot()`` without ``ax``) are drawn in this style; in axes given by the
caller only the colors and the labels come from here. To style a whole session:

    >>> from ramanchada2.misc.plot_style import apply_style
    >>> apply_style()
"""
from __future__ import annotations

from contextlib import nullcontext
from functools import lru_cache

import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib import font_manager

# Categorical palette, used in this order; adjacent colors stay distinct for color-blind readers.
PALETTE = [
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
]

# Roles, so that the same thing has the same color in all plots.
COLORS = {
    "reference": "#191919",
    "measured": PALETTE[0],
    "calibrated": PALETTE[1],
    "fit": PALETTE[7],
    "warn": PALETTE[7],
    "neutral": "#666666",
    "grid": "#c4c4c4",
}

SEQUENTIAL_CMAP = "viridis"

PANEL_WIDTH = 3.6  # inches
PANEL_HEIGHT = 3.2
MAX_WIDTH = 10.8

RAMAN_SHIFT_LABEL = "Raman shift / cm⁻¹"

_TEXT = "#191919"
_FRAME = "#444444"


def panel_figsize(n_cols=1, n_rows=1, height=PANEL_HEIGHT, width=PANEL_WIDTH):
    """Figure size (inches) for a grid of panels."""
    return min(width * n_cols, MAX_WIDTH), height * n_rows


def unit_label(unit):
    """Unit as shown in the axis labels."""
    return "cm⁻¹" if unit in ("cm-1", "cm^-1", "1/cm") else str(unit)


@lru_cache(maxsize=None)
def _fonts():
    """Installed sans-serif fonts. DejaVu Sans comes with matplotlib and has the
    glyphs missing in the others, e.g. the superscript minus of cm⁻¹."""
    installed = {font.name for font in font_manager.fontManager.ttflist}
    return [name for name in ("Arial", "Helvetica", "Liberation Sans") if name in installed][:1] + ["DejaVu Sans"]


def style_params():
    """The style as matplotlib rcParams."""
    return {
        "font.family": _fonts(),
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "regular",
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.titlesize": 11,
        "mathtext.default": "regular",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "axes.edgecolor": _FRAME,
        "axes.labelcolor": _TEXT,
        "text.color": _TEXT,
        "xtick.color": _FRAME,
        "ytick.color": _FRAME,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "grid.alpha": 1.0,
        "lines.linewidth": 1.4,
        "lines.markersize": 4.5,
        "patch.linewidth": 0.6,
        "errorbar.capsize": 0,
        "axes.prop_cycle": cycler(color=PALETTE),
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "image.cmap": SEQUENTIAL_CMAP,
        "figure.facecolor": "white",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }


def apply_style():
    """Use the style for all plots of the session."""
    mpl.rcParams.update(style_params())


def style_context():
    """Context manager: the style inside, the settings of the caller again after it."""
    return mpl.rc_context(style_params())


def style_of(ax):
    """Context manager for drawing into ``ax`` (axes, array of axes or None for a new figure).

    The style for a new figure and for axes made by `subplots`, the settings of the caller otherwise.
    """
    first = ax if ax is None or hasattr(ax, "plot") else ax[0]
    return style_context() if first is None or getattr(first, "_ramanchada2_style", False) else nullcontext()


def subplots(nrows=1, ncols=1, figsize=None, **kwargs):
    """``plt.subplots`` in the style. Draw into the axes within `style_context` or `style_of` too."""
    with style_context():
        if figsize is None:
            figsize = panel_figsize(ncols, nrows) if ncols > 1 else panel_figsize(width=5.4, n_rows=nrows)
        kwargs.setdefault("layout", "constrained")
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, **kwargs)
        for ax in fig.axes:
            _keep_tick_style(ax)
            ax._ramanchada2_style = True
    return fig, axes


def _keep_tick_style(ax):
    # matplotlib creates ticks when the figure is drawn, i.e. after style_context has ended
    ax.tick_params(
        axis="both", which="major", direction="out", length=3.5, width=0.8, color=_FRAME,
        labelsize=8, labelcolor=_FRAME, grid_color=COLORS["grid"], grid_linewidth=0.6,
        grid_linestyle="-", grid_alpha=1.0)
    try:
        ax.tick_params(axis="both", labelfontfamily=_fonts())
    except ValueError:  # matplotlib < 3.8
        pass


def stem(ax, x, y, color, label=None, marker="o", faint=False):
    """Stem plot with thin lines in one color and without its own base line.

    ``faint`` draws lighter stems and hollow markers.
    """
    container = ax.stem(x, y, basefmt=" ", label=label)
    container.stemlines.set(color=color, linewidth=1.2, alpha=0.4 if faint else 1)
    container.markerline.set(color=color, markersize=4, marker=marker)
    if faint:
        container.markerline.set(markerfacecolor="white", markeredgewidth=0.8)
    return container
