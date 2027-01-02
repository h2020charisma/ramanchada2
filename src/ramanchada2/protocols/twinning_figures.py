"""Figures of the twinning, after the example figures of CWA 18134:2024.

- `plot_baseline`: Figure 7 (Annex C), spectra before and after the baseline removal.
- `plot_harmonization`: Figure 8 a) and b) (Annex D), spectra before and after applying the CF, with
  the fingerprint range enlarged below, only for the highest laser power.
- `plot_evaluation`: Figure 8 c), laser power regression lines, and the verification of section 6.5
  (Figure 5): corrected intensities on the line of the reference instrument, and Q_HI.

As in the CWA: the reference instrument RI_R solid, the twinned one RI_T dashed, one color for each
laser power; in the enlarged range RI_R black and RI_T red. In the regression RI_R black squares and RI_T red circles.
"""

from __future__ import annotations

import re

import matplotlib as mpl
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from ramanchada2.misc.plot_style import (
    COLORS,
    LIGHT_GRID,
    PALETTE,
    RAMAN_SHIFT_LABEL,
    SEQUENTIAL_CMAP,
    style_context,
    style_of,
    subplots,
)

RI_R, RI_T = COLORS["reference"], COLORS["fit"]
ZOOM = (600, 1300)  # cm-1, the range enlarged in Figure 8 of the CWA
SCALE_FROM = 200  # cm-1; below it are the edge of the laser filter and the strongest band, cut as in Figure 8
QHI_VERY_GOOD = 0.9  # section 6.5
WIDTH = 7.2  # inches, two columns of a journal


def _panel(ax, letter, title):
    # a fixed height above the exponent of the axis, so that the titles of a row are in line
    ax.set_title(f"({letter}) {title}", loc="left", fontsize=9, y=1, pad=15)
    ax.grid(True, **LIGHT_GRID)
    _scientific(ax)


def _scientific(ax):
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 4), useMathText=True)


def power_colors(n):
    """One color for each laser power, of different hues; a single spectrum has the color of RI_T."""
    if n == 1:
        return [RI_T]
    hues = [color for color in PALETTE if color != RI_T]
    return hues[:n] if n <= len(hues) else [mpl.colormaps[SEQUENTIAL_CMAP](v) for v in np.linspace(0, 0.85, n)]


def _laser(frame):
    return int(float(frame["laser_wl"].iloc[0]))


def instrument(frame):
    """Name of the instrument: device_id without the laser wavelength, which is in the title."""
    row = frame.iloc[0]
    if "device_id" in frame:
        return re.sub(rf"\s*\b{_laser(frame)}(\.0)?\s*(nm)?$", "", str(row["device_id"]))
    return " ".join(str(row[name]) for name in ("provider", "device") if name in frame)


def _powers(frame, normalized=False):
    """Laser powers and their unit."""
    suffix = "_normalized" if normalized else ""
    for column, unit in (("laser_power_mW", "mW"), ("laser_power_percent", "%")):
        if column + suffix in frame:
            return frame[column + suffix].to_numpy(dtype=float), unit
    raise ValueError(f"No column with the {'normalized ' if normalized else ''}laser power")


def _spectra(ax, spectra, colors, linestyle, linewidth=0.8):
    for spe, color in zip(spectra, colors):
        ax.plot(spe.x, spe.y, linestyle=linestyle, color=color, linewidth=linewidth)


def _highest_power(ax, spectra_r, spectra_t, row, window, labels=None):
    """The pair of spectra with the highest laser power, one color for each instrument: colors of the laser
    powers leave only the dashes to tell the instruments apart, which overlapping spectra hide."""
    pair_r, pair_t = spectra_r[row:row + 1], spectra_t[row:row + 1]
    _spectra(ax, pair_r, [RI_R], "-", 1.0)
    _spectra(ax, pair_t, [RI_T], (0, (3, 1.5)), 1.3)
    _limits(ax, pair_r, pair_t, window=window)
    if labels:
        ax.legend(ax.get_lines(), labels, loc="lower right", bbox_to_anchor=(1.02, 0.98), ncol=2, fontsize=7,
                  columnspacing=1, borderaxespad=0)  # above the panel, the bands fill it


def _limits(ax, *groups, window=None):
    """Range of the spectra; the height without what is below SCALE_FROM."""
    spectra = [spe for group in groups for spe in group]
    lo, hi = window or (min(spe.x.min() for spe in spectra), max(spe.x.max() for spe in spectra))
    ax.set_xlim(lo, hi)
    y = [spe.y[(spe.x >= max(lo, SCALE_FROM)) & (spe.x <= hi)] for spe in spectra]
    y = np.concatenate([part for part in y if len(part)] or [np.array([0.0, 1.0])])
    top = np.nanmax(y)
    if np.isfinite(top) and top > 0:
        ax.set_ylim(min(-0.03 * top, max(np.nanmin(y), -0.2 * top)), 1.06 * top)


def _spectra_legend(fig, reference, twinned, labels, colors, title):
    handles = []
    if reference is not None:
        handles.append(Line2D([], [], color=RI_R, linewidth=1, label=f"RI$_R$ {instrument(reference)}"))
    handles.append(Line2D([], [], color=RI_R, linewidth=1, linestyle="--", label=f"RI$_T$ {instrument(twinned)}"))
    handles += [Line2D([], [], color=color, linewidth=1.6, label=label) for color, label in zip(colors, labels)]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=7, title_fontsize=7,
               title=f"{_laser(twinned)} nm, colors: {title}")


def _pair_figure(reference, twinned, panels, zoom=None, sample=False):
    """Two panels (title, spectra of RI_R, spectra of RI_T), with zoom two below for the highest laser power."""
    powers, unit = _powers(twinned, normalized=not sample)
    colors = power_colors(len(twinned))
    # another sample is measured at any laser powers, only one of RI_R is used
    colors_r = [RI_R] * (0 if reference is None else len(reference)) if sample else colors
    zooms = [zoom] if zoom else []
    with style_context():
        fig, axes = subplots(1 + len(zooms), 2, figsize=(WIDTH, 3.1 + 2.1 * len(zooms)), squeeze=False)
        for column, (letter, (title, spectra_r, spectra_t)) in enumerate(zip("ab", panels)):
            ax = axes[0, column]
            _panel(ax, letter, title)
            _spectra(ax, spectra_r, colors_r, "-")
            _spectra(ax, spectra_t, colors, "--")
            _limits(ax, spectra_r, spectra_t)
            if zooms:
                below = axes[1, column]
                highest = int(np.nanargmax(powers))
                # without the instruments, they are in the legend of the figure: long names cover the axis exponent
                names = [f"{name}, {powers[highest]:.3g} {unit}"
                         for name, frame in (("RI$_R$", reference), ("RI$_T$", twinned)) if frame is not None]
                _highest_power(below, spectra_r, spectra_t, highest, zoom, names if column == 0 else None)
                below.grid(True, **LIGHT_GRID)
                _scientific(below)
                (lo, hi), (bottom, top) = below.get_xlim(), below.get_ylim()
                bottom, top = max(bottom, 0.8 * ax.get_ylim()[0]), min(top, 0.99 * ax.get_ylim()[1])
                ax.add_patch(Rectangle((lo, bottom), hi - lo, top - bottom, fill=False, linestyle=(0, (4, 2)),
                                       edgecolor=COLORS["neutral"], linewidth=0.9, zorder=4))
        for ax in axes[-1]:
            ax.set_xlabel(RAMAN_SHIFT_LABEL)
        for ax in axes[:, 0]:
            ax.set_ylabel("Intensity / a.u.")
        _spectra_legend(fig, reference, twinned, [f"{power:.3g} {unit}" for power in powers], colors,
                        f"laser power of RI$_{'T' if sample else 'R'}$")
    return fig


def plot_baseline(cmp):
    """CWA 18134 Figure 7, for the range used for the twinning.

    The spectra of the twinned instrument are drawn with Formulas 1 and 2 applied, in both panels.

    Args:
        cmp: TwinningComponent after derive_model()

    Returns:
        Figure
    """
    def before(frame, factors):
        return [spe.trim_axes(method="x-axis", boundaries=cmp.window) * float(factor)
                for spe, factor in zip(frame["spectrum"], factors)]

    reference, twinned = cmp.reference, cmp.twinned
    return _pair_figure(reference, twinned, [
        ("before baseline removal", before(reference, np.ones(len(reference))),
         before(twinned, twinned["laser_power_ratio"] * twinned["time_ratio"])),
        ("after baseline removal", list(reference["spe_processed"]), list(twinned["spe_processed"]))])


def plot_harmonization(reference, twinned, cf, tag=None):
    """CWA 18134 Figure 8 a) and b).

    Args:
        reference, twinned: frames of the TwinningComponent after derive_model(), or those
            returned by harmonize_sample() (the reference can be None then)
        cf: correction factor
        tag: name of the other sample (section 7), for frames of harmonize_sample()

    Returns:
        Figure
    """
    spectra_r = [] if reference is None else list(reference["spe_processed"])
    prefix = f"{tag} " if tag else ""
    panels = [(f"{prefix}before applying the CF", spectra_r, list(twinned["spe_processed"])),
              (f"{prefix}after applying the CF ({cf:.3g})", spectra_r, list(twinned["spectrum_harmonized"]))]
    x = twinned["spe_processed"].iloc[0].x
    zoom = ZOOM if tag is None and x.min() < ZOOM[0] and x.max() > ZOOM[1] else None
    return _pair_figure(reference, twinned, panels, zoom=zoom, sample=tag is not None)


def equation(intercept, slope):
    """Regression line, e.g. "y = 3119·LP − 436"."""
    def number(value):
        if value != 0 and not 0.01 <= abs(value) < 1e5:
            mantissa, exponent = f"{value:.2e}".split("e")
            return f"{mantissa}·10$^{{{int(exponent)}}}$"
        return f"{value:.0f}" if abs(value) >= 100 else f"{value:.3g}"
    return f"y = {number(slope)}·LP {'−' if intercept < 0 else '+'} {number(abs(intercept))}"


def plot_evaluation(cmp, ax=None):
    """CWA 18134 Figure 8 c) and the verification of section 6.5.

    Args:
        cmp: TwinningComponent after derive_model()
        ax: two or three axes; None: a new figure

    Returns:
        array of axes: regression lines, corrected intensities on the line of RI_R, Q_HI (not
        drawn if only two axes are given)
    """
    reference, twinned = cmp.reference, cmp.twinned
    power, unit = _powers(reference, normalized=True)
    line = np.array([0, power.max() * 1.05])

    def points(ax, y, color, marker, label, **style):
        ax.plot(power, y.astype(float), marker, color=color, markersize=5, zorder=3, label=label, **style)

    def regression(ax, coefficients, color):
        intercept, slope = coefficients
        ax.plot(line, intercept + slope * line, "-", color=color, linewidth=1)

    with style_of(ax):
        axes = ax
        if axes is None:
            fig, axes = subplots(1, 3, figsize=(WIDTH, 3.2))
            fig.suptitle(f"RI$_R$ {instrument(reference)}, RI$_T$ {instrument(twinned)}, {_laser(reference)} nm",
                         fontsize=9)
        _panel(axes[0], "a", "Power regression lines")
        for frame, coefficients, color, marker, name in (
                (reference, cmp.linreg_reference, RI_R, "s", "RI$_R$"),
                (twinned, cmp.linreg_twinned, RI_T, "o", "RI$_T$")):
            points(axes[0], frame["peak_intensity"], color, marker,
                   f"{name}: {equation(*coefficients)}\nR² = {cmp.r_squared(frame):.3f}")
            regression(axes[0], coefficients, color)
        axes[0].set_ylabel(f"Intensity at {cmp.reference_band_nm:g} cm⁻¹ / a.u.")

        _panel(axes[1], "b", f"RI$_T$ × CF, CF = {cmp.correction_factor:.3g}")
        points(axes[1], reference["peak_intensity"], RI_R, "s", "RI$_R$")
        regression(axes[1], cmp.linreg_reference, RI_R)
        points(axes[1], twinned["peak_intensity"].astype(float) * cmp.correction_factor, RI_T, "o",
               "RI$_T$ corrected (× CF)", markerfacecolor="none", markeredgewidth=1.2)
        for part in axes[:2]:
            part.set_ylim(bottom=min(0, part.get_ylim()[0]))

        if len(axes) > 2:
            qhi = 1 - np.abs(reference["area"].to_numpy(dtype=float) - twinned["area_harmonized"].to_numpy(dtype=float)
                             ) / reference["area"].to_numpy(dtype=float)
            _panel(axes[2], "c", f"Q$_{{HI}}$, mean {qhi.mean():.2f}".replace("-", "−"))
            axes[2].ticklabel_format(axis="y", style="plain")
            axes[2].plot(power, qhi, "D-", color=COLORS["neutral"], markersize=5, linewidth=0.8,
                         label="Q$_{HI}$, whole spectrum")
            axes[2].axhline(QHI_VERY_GOOD, color=RI_R, linestyle="--", linewidth=1,
                            label=f"{QHI_VERY_GOOD}, very good above it")
            axes[2].set_ylim(min(0, 1.1 * qhi.min()), 1.05)
            axes[2].set_ylabel("Q$_{HI}$")
        for part in axes[:3]:
            part.set_xlim(0, line[1])
            part.set_xlabel(f"Laser power of RI$_R$ / {unit}")
            # below the panel: the points and lines take the whole panel
            part.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=7)
    return axes
