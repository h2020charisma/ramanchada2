"""Figures of the wavelength (x) and the relative intensity (y) calibration.

``plot()`` of the calibration components and of the calibration model draw these figures:

- `plot_x_calibration`: which measured peaks are matched to which reference lines, the calibration
  curve, the correction it applies and what is left after it;
- `plot_y_calibration`: the measured intensity standard with the curve fitted to it, the correction
  factor and optionally a sample before and after the correction, a part of it also enlarged.

The panels are separate functions, to draw them into other axes.
"""
from __future__ import annotations

import numpy as np

from ramanchada2.misc.plot_style import (
    COLORS,
    LIGHT_GRID,
    RAMAN_SHIFT_LABEL,
    style_context,
    subplot_mosaic,
    unit_label,
)
from ramanchada2.spectrum import Spectrum

from .interpolators import CustomPChipInterpolator, CustomRBFInterpolator

MEASURED, REFERENCE, CURVE = COLORS["measured"], COLORS["fit"], COLORS["reference"]
STEMS = 0.2  # length of the highest stem, as part of the wavelength range
STATUS_NOTE = "● matched   × rejected as outlier   ○ not matched"
# unmatched first, the matched ones are drawn on top
STATUS_STYLE = {
    "unmatched": (0.4, dict(marker="o", markerfacecolor="white", markeredgewidth=0.8)),
    "rejected": (1, dict(marker="x")),
    "matched": (1, dict(marker="o")),
}
# order of the axes in the figures
X_PANELS = ("matches", "correction", "residuals", "silicon")
Y_PANELS = ("standard", "deviation", "factor", "sample", "zoom")
# cm-1, enlarged by default: C–H bands, e.g. of polystyrene. They are far from the band used for the
# normalization, so the correction is large there.
CH_BANDS = (2800, 3100)
FACTOR_TICKS = (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)


# --------------------------------------------------------
# x calibration
# --------------------------------------------------------
def _calibrated(component, x):
    """Positions after the calibration curve (a constant offset if there was only one pair)."""
    model, x = component.model, np.asarray(x, dtype=float)
    if np.isscalar(model):
        return x + model
    if isinstance(model, CustomRBFInterpolator):
        return np.asarray(model(x.reshape(-1, 1)), dtype=float)
    return np.asarray(model(x), dtype=float)


def matched_pairs(component):
    """Measured and reference positions of the pairs, and which of them the curve is derived from."""
    pairs = getattr(component, "matched_peaks", None)
    if pairs is None or not {"spe", "reference"} <= set(pairs.columns):
        return np.array([]), np.array([]), np.array([], dtype=bool)
    used = (pairs["inlier_mask"].to_numpy(dtype=bool) if "inlier_mask" in pairs.columns
            else np.ones(len(pairs), dtype=bool))
    return pairs["spe"].to_numpy(dtype=float), pairs["reference"].to_numpy(dtype=float), used


def _measured_peaks(component):
    """Positions and heights. A model loaded from JSON has only the matched ones, all with height 1."""
    peaks = getattr(component, "spe_pos_dict", None)
    if peaks:
        return np.array(list(peaks.keys()), dtype=float), np.array(list(peaks.values()), dtype=float)
    positions = matched_pairs(component)[0]
    return positions, np.ones(len(positions))


def _status(component, column, positions):
    if len(matched_pairs(component)[0]):
        return component._match_status(column, positions)
    return np.full(len(positions), "matched", dtype=object)


def decreasing_points(y):
    """Both end points of each decreasing step of a curve, and the number of these steps."""
    decreasing = np.diff(y) < 0
    points = np.zeros(len(y), dtype=bool)
    points[:-1] |= decreasing
    points[1:] |= decreasing
    return points, int(np.count_nonzero(decreasing))


def _peak_range(*positions):
    positions = [p for p in positions if len(p)]
    lo, hi = min(p.min() for p in positions), max(p.max() for p in positions)
    return lo, hi, (hi - lo) or 1.0


def _stems(ax, positions, heights, status, color, base, horizontal=False):
    lines = ax.hlines if horizontal else ax.vlines
    for name, (alpha, marker) in STATUS_STYLE.items():
        sel = status == name
        if not sel.any():
            continue
        tips = base + heights[sel]
        lines(positions[sel], base, tips, color=color, linewidth=1.2, alpha=alpha)
        xy = (tips, positions[sel]) if horizontal else (positions[sel], tips)
        ax.plot(*xy, linestyle="", color=color, markersize=4, zorder=3, **marker)


def _pairs(ax, x, y, used):
    ax.plot(x[used], y[used], "o", color=CURVE, markersize=3, zorder=3)
    ax.plot(x[~used], y[~used], "x", color=CURVE, markersize=5, zorder=3)


def _curve(ax, x, y, bad, x_used, label=None, dashed_extrapolation=True):
    style = dict(color=CURVE, linewidth=1.0)
    if dashed_extrapolation and len(x_used):
        lo, hi = x_used.min(), x_used.max()
        inside = (x >= lo) & (x <= hi)
        ax.plot(x[inside], y[inside], label=label, **style)
        name = None if label is None else "extrapolated"
        for part in (x <= lo, x >= hi):
            if part.any():
                ax.plot(x[part], y[part], linestyle=(0, (4, 3)), label=name, **style)
                name = None  # one legend entry for both ends
    else:
        ax.plot(x, y, label=label, **style)
    if bad.any():
        ax.plot(x, np.where(bad, y, np.nan), color=COLORS["warn"], linewidth=2.5,
                label=None if label is None else "non-monotonic")


def _x_units(component):
    return "pixel" if component.spe_units == "pixel" else unit_label(component.ref_units)


def plot_matched_peaks(component, ax, npoints=2000, dashed_extrapolation=True):
    """All measured (x axis) and reference peaks (y axis), lines from the matched ones to the curve.

    The peaks are stems with intensities relative to the highest one. Returns the number of
    non-monotonic steps of the curve.
    """
    spe, spe_y = _measured_peaks(component)
    ref = np.array(list(component.ref.keys()), dtype=float)
    ref_y = np.asarray(component._reference_intensities(), dtype=float)
    x, y, used = matched_pairs(component)

    # one range for both axes, unless the measured positions are pixels
    pixel = component.spe_units == "pixel"
    x_lo, x_hi, x_span = _peak_range(spe) if pixel and len(spe) else _peak_range(spe, ref)
    y_lo, y_hi, y_span = _peak_range(ref) if pixel else (x_lo, x_hi, x_span)
    x_base, y_base = x_lo - (STEMS + 0.06) * x_span, y_lo - (STEMS + 0.06) * y_span
    # the measured stems stand on the x axis (length in y units), the reference stems on the y axis
    spe_h = spe_y / spe_y.max() * STEMS * y_span if len(spe) else spe_y
    ref_h = ref_y / ref_y.max() * STEMS * x_span

    if len(x):
        x_tip = y_base + np.array([spe_h[np.argmin(np.abs(spe - v))] for v in x])
        y_tip = x_base + np.array([ref_h[np.argmin(np.abs(ref - v))] for v in y])
        for sel, style in ((used, "-"), (~used, (0, (3, 2)))):
            ax.vlines(x[sel], x_tip[sel], y[sel], color=MEASURED, linewidth=0.5, alpha=0.45, linestyle=style)
            ax.hlines(y[sel], y_tip[sel], x[sel], color=REFERENCE, linewidth=0.5, alpha=0.45, linestyle=style)

    n_bad = 0
    if component.model is not None:
        grid = np.linspace(x_lo, x_hi, npoints)
        curve = _calibrated(component, grid)
        bad, n_bad = decreasing_points(curve)
        _curve(ax, grid, curve, bad, x[used], dashed_extrapolation=dashed_extrapolation)
    _pairs(ax, x, y, used)

    _stems(ax, spe, spe_h, _status(component, "spe", spe), MEASURED, y_base)
    _stems(ax, ref, ref_h, _status(component, "reference", ref), REFERENCE, x_base, horizontal=True)
    ax.hlines(y_base, x_lo, x_hi, color=CURVE, linewidth=0.6)
    ax.vlines(x_base, y_lo, y_hi, color=CURVE, linewidth=0.6)

    ax.set_xlim(x_base - 0.02 * x_span, x_hi + 0.03 * x_span)
    ax.set_ylim(y_base - 0.02 * y_span, y_hi + 0.03 * y_span)
    ax.set_xticks([t for t in ax.get_xticks() if x_lo - 0.03 * x_span <= t <= x_hi + 0.03 * x_span])
    ax.set_yticks([t for t in ax.get_yticks() if y_lo - 0.03 * y_span <= t <= y_hi + 0.03 * y_span])
    ax.set_xlabel(f"{component.sample} peaks (measured) / {_x_units(component)}", color=MEASURED)
    ax.set_ylabel(f"Reference peaks / {unit_label(component.ref_units)}", color=REFERENCE)
    if len(x) and not ax.get_title():
        ax.set_title(STATUS_NOTE, fontsize=8, color=COLORS["neutral"])
    return n_bad


def plot_correction(component, ax, npoints=2000, dashed_extrapolation=True):
    """The shift the calibration applies: reference - measured position."""
    x, y, used = matched_pairs(component)
    lo, hi, _ = _peak_range(_measured_peaks(component)[0], np.array(list(component.ref.keys()), dtype=float))
    grid = np.linspace(lo, hi, npoints)
    curve = _calibrated(component, grid)
    degree = getattr(component.model, "degree", None)
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.6)
    _curve(ax, grid, curve - grid, decreasing_points(curve)[0], x[used],
           label="calibration curve" if degree is None else f"polynomial degree {degree}",
           dashed_extrapolation=dashed_extrapolation)
    _pairs(ax, x, y - x, used)
    ax.set_ylabel(f"Reference − measured / {unit_label(component.ref_units)}")
    ax.set_title("Correction", fontsize=9)
    ax.legend(fontsize=7)


def plot_residuals(component, ax):
    """What is left after the calibration: reference - calibrated position.

    The y axis is scaled to the pairs used for the curve, the rejected ones can be far outside.
    """
    x, y, used = matched_pairs(component)
    residuals = y - _calibrated(component, x) if len(x) else y
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.6)
    _pairs(ax, x, residuals, used)
    if used.any():
        limit = 1.25 * np.abs(residuals[used]).max() or 1e-3
        ax.set_ylim(-limit, limit)
        outside = int((np.abs(residuals[~used]) > limit).sum())
        note = f"\n{outside} rejected outside the scale" if outside else ""
        rms = np.sqrt(np.mean(residuals[used] ** 2))
        ax.set_title(f"Residuals: RMS {rms:.3f} {unit_label(component.ref_units)}, {used.sum()} pairs used{note}",
                     fontsize=9)
    ax.set_xlabel(f"{component.sample} peaks (measured) / {_x_units(component)}")
    ax.set_ylabel(f"Reference − calibrated / {unit_label(component.ref_units)}")


def plot_silicon(before, after, ax, reference=520.45, window=50):
    """The silicon band before and after the calibration, both with height 1.

    Args:
        before: spectrum before the calibration in cm-1, or None if it is in other units
        after: calibrated spectrum
        reference: position of the band, cm-1
        window: range shown on both sides of the band, cm-1
    """
    for spe, color, style, name in ((before, MEASURED, "-", "before"), (after, COLORS["calibrated"], "--", "after")):
        if spe is None:
            continue
        near = np.abs(spe.x - reference) <= window
        if not near.any():
            continue
        y = spe.y[near] - np.nanmin(spe.y[near])
        ax.plot(spe.x[near], y / (np.nanmax(y) or 1), style, color=color, label=f"{name} calibration")
    ax.axvline(reference, color=CURVE, linestyle=":", linewidth=1, label=f"reference {reference:g} cm⁻¹")
    ax.set_xlim(reference - window, reference + window)
    ax.set_xlabel(RAMAN_SHIFT_LABEL)
    ax.set_ylabel("Normalized intensity")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=7)


def plot_x_calibration(component, title=None, si_peak=None, dashed_extrapolation=True):
    """Figure with the matched peaks, the correction and the residuals of an x calibration.

    Args:
        component: XCalibrationComponent
        title: of the figure
        si_peak: calibrated wavelength of the silicon band (nm); it is marked on the curve and an
            empty panel for the silicon spectrum is added
        dashed_extrapolation: draw the curve dashed beyond the first and the last matched line

    Returns:
        dict of axes: "matches", "correction", "residuals", "silicon". There is no "correction" for
        measured positions in pixels, because reference - measured has no meaning there, and
        only "matches" if no curve is derived yet.
    """
    pixel = component.spe_units == "pixel"
    if component.model is None:
        mosaic, size = [["matches"]], dict(figsize=(5.4, 5))
    else:
        mosaic = [["matches", "residuals"]] if pixel else [["matches", "correction"], ["matches", "residuals"]]
        size = dict(figsize=(10, 5))
    if si_peak is not None:
        mosaic = [row + ["silicon"] for row in mosaic]
        if len(mosaic[0]) == 3:
            size = dict(figsize=(13, 5), width_ratios=[1.3, 1.1, 1])
    with style_context():
        fig, axes = subplot_mosaic(mosaic, **size)
        for ax in axes.values():
            ax.grid(True, **LIGHT_GRID)
        n_bad = plot_matched_peaks(component, axes["matches"], dashed_extrapolation=dashed_extrapolation)
        if "correction" in axes:
            plot_correction(component, axes["correction"], dashed_extrapolation=dashed_extrapolation)
            axes["residuals"].sharex(axes["correction"])
        if "residuals" in axes:
            plot_residuals(component, axes["residuals"])
        if si_peak is not None:
            ax = axes["matches"]
            ax.axhline(si_peak, color=COLORS["neutral"], linewidth=0.9, linestyle=":")
            ax.annotate(f"Si {si_peak:.3f} nm", (1, si_peak), xycoords=("axes fraction", "data"), xytext=(0, 2),
                        textcoords="offset points", ha="right", va="bottom", fontsize=7, color=COLORS["neutral"])
        if n_bad:
            title = f"{title or ''}  Number of non-monotonic points: {n_bad}".strip()
        if title:
            fig.suptitle(title)
    return {name: axes[name] for name in X_PANELS if name in axes}


# --------------------------------------------------------
# y calibration
# --------------------------------------------------------
def intensity_standard(component):
    """x, measured (maximum 1), fitted and certified intensity in the certified range.

    The fit is None if it failed: the measured spectrum itself is interpolated then. The measured
    intensity is None for a model loaded from JSON, which has no spectrum.
    """
    certificate, model = component.ref, component.model
    interpolated = isinstance(model, CustomPChipInterpolator)
    if component.spe is not None:
        spe = component._trimmed_reference()
        x, y = np.asarray(spe.x, dtype=float), np.asarray(spe.y, dtype=float)
        y = y / np.max(np.abs(y))
    else:
        x = np.asarray(model.x, dtype=float) if interpolated else np.linspace(
            *(certificate.raman_shift or (100, 4000)), 500)
        y = np.asarray(model(x), dtype=float) if interpolated else None
        y = None if y is None else y / np.max(np.abs(y))
    fit = None if interpolated else np.asarray(model(x), dtype=float)
    return x, y, fit, np.asarray(certificate.Y(x), dtype=float)


def plot_intensity_standard(component, ax, ax_deviation=None):
    """Certified curve, measured standard and fit on one axis; measured - fit in ``ax_deviation``."""
    x, y, fit, certified = intensity_standard(component)
    name = component.ref.id.split("_", 1)[-1]  # without the laser, e.g. SRM2241
    ax.plot(x, certified / certified.max(), "--", color=CURVE, linewidth=1.2, label=f"certified ({name})")
    if y is not None:
        ax.plot(x, y, color=MEASURED, linewidth=0.8, alpha=0.7, label="measured")
    text = "no fit, the measured spectrum is interpolated"
    if fit is not None:
        order = component.ref.polynomial_order if component.fit_order is None else component.fit_order
        name = "equation of the certificate" if order is None else f"polynomial degree {order}"
        if component.model_method == "log":
            name = f"logarithm, polynomial degree {component.log_fit_order()}"
        ax.plot(x, fit, color=COLORS["fit"], linewidth=1.3, label=f"fit, {name}")
        text = ""
    low = min(0, *(np.nanmin(v) for v in (y, fit) if v is not None))
    ax.set_ylim(low - 0.02, 1.45)  # room for the legend
    ax.set_ylabel("Normalized intensity")
    ax.legend(loc="upper right", fontsize=7)
    if ax_deviation is None:
        ax.set_xlabel(RAMAN_SHIFT_LABEL)
        return
    if y is not None and fit is not None:
        deviation = 100 * (y - fit)
        ax_deviation.plot(x, deviation, color=MEASURED, linewidth=0.7)
        text = f"RMS {np.sqrt(np.mean(deviation ** 2)):.1f} %"
    ax_deviation.axhline(0, color=COLORS["neutral"], linewidth=0.6)
    ax_deviation.text(0.99, 0.95, text, transform=ax_deviation.transAxes, ha="right", va="top", fontsize=7)
    ax_deviation.set_ylabel("Meas. − fit\n/ % of max.", fontsize=8)
    ax_deviation.set_xlabel(RAMAN_SHIFT_LABEL)


def plot_correction_factor(component, ax, relative_to=1000.0):
    """The factor applied to the spectra, relative to one Raman shift, over the one of each measured point."""
    x, y, fit, certified = intensity_standard(component)
    with np.errstate(all="ignore"):
        factor = component.intensity_factor(x, relative_to=relative_to)
        if y is not None and fit is not None:
            measured = np.where(y > 0, certified / y / component.intensity_factor(relative_to), np.nan)
            ax.plot(x, measured, color=MEASURED, linewidth=0.6, alpha=0.6, label="certified / measured")
    factor[~(np.isfinite(factor) & (factor > 0))] = np.nan
    ax.plot(x, factor, color=COLORS["fit"], linewidth=1.4,
            label=f"certified / {'measured' if fit is None else 'fit'}")
    ax.axhline(1, color=COLORS["neutral"], linewidth=0.6)
    if np.isfinite(factor).any():
        # a fit close to zero gives a pole, the axis ends at the last tick then
        lo = max(0.8 * np.nanmin(factor), FACTOR_TICKS[0])
        hi = min(1.3 * np.nanmax(factor), FACTOR_TICKS[-1])
        if hi / lo > 8:
            ax.set_yscale("log")
            ticks = [t for t in FACTOR_TICKS if lo <= t <= hi]
            ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
            ax.minorticks_off()
        ax.set_ylim(lo, hi)
    ax.set_ylabel(f"Factor, 1 at {relative_to:g} cm⁻¹")
    ax.set_xlabel(RAMAN_SHIFT_LABEL)
    ax.legend(loc="upper left", fontsize=7)


def plot_before_after(before, after, band, ax):
    """A sample before and after the correction on one axis, both 1 at ``band`` (cm-1)."""
    top = 1.0
    for spe, color, name in ((before, MEASURED, "before"), (after, COLORS["calibrated"], "after")):
        near = spe.y[np.abs(spe.x - band) < 10]
        height = near.max() if len(near) else 0
        if not height > 0:
            continue
        ax.plot(spe.x, spe.y / height, color=color, linewidth=1.0, label=f"{name} correction")
        top = max(top, np.nanmax(spe.y / height))
    ax.set_ylim(-0.03, min(1.1 * top, 2.5))  # noise multiplied by a large factor can be higher
    ax.set_ylabel("Relative intensity")
    ax.set_xlabel(RAMAN_SHIFT_LABEL)
    if ax.lines:
        ax.legend(loc="upper center", fontsize=7)


def _plot_zoom(before, after, band, limits, ax, ax_sample):
    """A part of the sample next to the whole spectrum in ``ax_sample``."""
    ax.sharey(ax_sample)
    plot_before_after(before, after, band, ax)
    if ax.get_legend() is not None:  # the same as in ax_sample
        ax.get_legend().remove()
    title = "C–H bands" if limits == CH_BANDS else f"{limits[0]:g}–{limits[1]:g} cm⁻¹"
    ax.set_title(title, loc="left", fontsize=9)
    ax.set_xlim(*limits)
    ax.set_ylabel("")
    ax.tick_params(labelleft=False)


def _sample_parts(component, sample):
    """(name, band, before, after) of a sample given so or as an x-calibrated spectrum."""
    if not isinstance(sample, Spectrum):
        return sample
    before = sample if component.ref.raman_shift is None else component.ref.trim_axes(sample)
    return "Sample", float(before.x[np.argmax(before.y)]), before, component.process(before)


def plot_y_calibration(component, title=None, sample=None, relative_to=1000.0, zoom=CH_BANDS):
    """Figure of a relative intensity calibration: the standard, the correction factor and a sample.

    Args:
        component: YCalibrationComponent
        title: of the figure
        sample: x-calibrated spectrum of a sample, which is drawn before and after the correction,
            or (name, band in cm-1, spectrum before, spectrum after). None: no panel for it.
        relative_to: Raman shift (cm-1) where the factor is 1
        zoom: range (cm-1) of the sample that is enlarged in the last panel, with the same intensity axis.
            The panel is empty if the spectrum does not reach it. None: no such panel.

    Returns:
        dict of axes: "standard", "deviation", "factor", "sample", "zoom"
    """
    # few columns: each has to be wider than the axis labels in it, or the layout collapses
    mosaic = [["standard"] * 3 + ["factor"] * 3] * 3 + [["deviation"] * 3 + ["factor"] * 3]
    if sample is not None:
        mosaic += [["sample"] * 6 if zoom is None else ["sample"] * 4 + ["zoom"] * 2] * 3

    def panel(name, letter, text):
        axes[name].set_title(f"({letter}) {text}", loc="left", fontsize=9)

    with style_context():
        fig, axes = subplot_mosaic(mosaic, figsize=(7.2, 3.6 if sample is None else 6))
        for ax in axes.values():
            ax.grid(True, **LIGHT_GRID)
        panel("standard", "a", "Intensity standard")
        axes["deviation"].sharex(axes["standard"])
        axes["standard"].tick_params(labelbottom=False)
        plot_intensity_standard(component, axes["standard"], axes["deviation"])
        panel("factor", "b", "Correction factor")
        plot_correction_factor(component, axes["factor"], relative_to=relative_to)
        if sample is not None:
            name, band, before, after = _sample_parts(component, sample)
            panel("sample", "c", f"{name}, both normalized to the band at {band:.0f} cm⁻¹")
            plot_before_after(before, after, band, axes["sample"])
            if zoom is not None:
                _plot_zoom(before, after, band, tuple(zoom), axes["zoom"], axes["sample"])
        if title:
            fig.suptitle(title)
    return {name: axes[name] for name in Y_PANELS if name in axes}
