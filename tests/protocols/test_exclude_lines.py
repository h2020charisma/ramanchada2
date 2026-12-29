"""``exclude_lines``: leave Ne reference lines out of the matching, fit and resolution.

Synthetic spectra (delta lines convolved with a Gaussian) keep the tests fast. Only the
785 nm reference is used.
"""

import warnings

import numpy as np
import pytest

import ramanchada2 as rc2
import ramanchada2.misc.constants as rc2const
from ramanchada2.misc.utils.ramanshift_to_wavelength import abs_nm_to_shift_cm_1
from ramanchada2.protocols.calibration.calibration_model import CalibrationModel
from ramanchada2.protocols.calibration.resolution import fit_neon_peaks
from ramanchada2.protocols.calibration.xcalibration import exclude_reference_lines

LASER = 785
EXCLUDED = [811.85, 878.38]
_WINDOW = (300.0, 1500.0)  # cm-1; contains both excluded lines (421 and 1350 cm-1)
_SEED = 1


def _synthetic_neon():
    """Perfectly calibrated neon spectrum in cm-1 (tiny noise so the MAD is non-zero)."""
    lines_cm1 = abs_nm_to_shift_cm_1(np.array(list(rc2const.NEON_WL[LASER])), LASER)
    lines_cm1 = lines_cm1[(lines_cm1 > _WINDOW[0] + 20) & (lines_cm1 < _WINDOW[1] - 20)]
    xaxis = np.linspace(*_WINDOW, 1300)
    spe = rc2.spectrum.from_delta_lines(dict(zip(lines_cm1, [1000.0] * len(lines_cm1))), xaxis=xaxis)
    return spe.convolve("gaussian", sigma=3).add_gaussian_noise(0.02, rng_seed=_SEED)


def _synthetic_si():
    xaxis = np.linspace(500, 540, 100)
    spe = rc2.spectrum.from_delta_lines({520.45: 1000.0}, xaxis=xaxis).convolve("gaussian", sigma=3)
    return spe.add_gaussian_noise(0.02, rng_seed=_SEED)


def _has_line(values_nm, line, tol=0.05):
    return bool(np.any(np.abs(np.asarray(list(values_nm), dtype=float) - line) <= tol))


# --- exclude_reference_lines helper ------------------------------------------------


def test_helper_none_or_empty_returns_ref_unchanged():
    ref = rc2const.NEON_WL[LASER]
    assert exclude_reference_lines(ref, None, "nm", LASER) is ref
    assert exclude_reference_lines(ref, [], "nm", LASER) is ref


def test_helper_does_not_mutate_input():
    ref = dict(rc2const.NEON_WL[LASER])
    snapshot = dict(ref)
    out = exclude_reference_lines(ref, EXCLUDED, "nm", LASER)
    assert ref == snapshot
    assert out is not ref
    assert len(out) == len(ref) - 2
    assert not _has_line(out, 811.85) and not _has_line(out, 878.38)


def test_helper_cm1_reference():
    ref_cm1 = {float(abs_nm_to_shift_cm_1(k, LASER)): v for k, v in rc2const.NEON_WL[LASER].items()}
    out = exclude_reference_lines(ref_cm1, EXCLUDED, "cm-1", LASER)
    assert len(out) == len(ref_cm1) - 2
    assert set(out) <= set(ref_cm1)  # original cm-1 keys are kept


def test_helper_warns_for_unmatched_line():
    with pytest.warns(UserWarning, match="700"):
        out = exclude_reference_lines(rc2const.NEON_WL[LASER], [811.85, 700.0], "nm", LASER)
    assert len(out) == len(rc2const.NEON_WL[LASER]) - 1


def test_no_warning_when_all_lines_match():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        exclude_reference_lines(rc2const.NEON_WL[LASER], EXCLUDED, "nm", LASER)


# --- through the calibration model ---------------------------------------------------


def _factory(**kw):
    return CalibrationModel.calibration_model_factory(
        LASER,
        _synthetic_neon(),
        _synthetic_si(),
        find_kw={"wlen": 100, "width": 1},
        interpolator_method="pchip",
        si_profile="Gaussian",
        **kw,
    )


def test_exclude_lines_in_factory():
    full_before = dict(rc2const.NEON_WL[LASER])
    xcal_all = _factory().components[0]
    # not vacuous: without exclusion both lines are matched
    assert _has_line(xcal_all.matched_peaks["reference"], 811.85)
    assert _has_line(xcal_all.matched_peaks["reference"], 878.38)

    xcal = _factory(exclude_lines=EXCLUDED).components[0]
    assert len(xcal.ref) == len(full_before) - 2
    for line in EXCLUDED:
        assert not _has_line(xcal.ref, line)
        assert not _has_line(xcal.matched_peaks["reference"], line)
    assert _has_line(xcal.matched_peaks["reference"], 813.64)  # neighbours still matched
    # the shared constant is untouched
    assert rc2const.NEON_WL[LASER] == full_before


def test_exclude_lines_in_derive_model_x():
    calmodel = CalibrationModel(LASER)
    model_neon, _ = calmodel.derive_model_x(
        _synthetic_neon(),
        "cm-1",
        None,
        "nm",
        _synthetic_si(),
        find_kw={"wlen": 100, "width": 1},
        interpolator_method="pchip",
        exclude_lines=EXCLUDED,
    )
    assert not _has_line(model_neon.ref, 811.85)
    assert not _has_line(model_neon.matched_peaks["reference"], 878.38)


def test_unmatched_exclude_line_warns_in_factory():
    with pytest.warns(UserWarning, match="700"):
        calmodel = _factory(exclude_lines=[700.0])
    assert len(calmodel.components[0].ref) == len(rc2const.NEON_WL[LASER])


# --- resolution -------------------------------------------------------------------


def test_fit_neon_peaks_drops_excluded_lines():
    spe = _synthetic_neon()
    all_peaks = fit_neon_peaks(spe, LASER)
    kept = fit_neon_peaks(spe, LASER, exclude_lines=EXCLUDED)

    excluded_cm1 = abs_nm_to_shift_cm_1(np.array([811.85495, 878.37539]), LASER)
    assert len(all_peaks) > 6
    for c in excluded_cm1:  # found without exclusion, so the test is not vacuous
        assert np.any(np.abs(all_peaks["ref_line"].values - c) < 1e-6)
        assert not np.any(np.abs(kept["ref_line"].values - c) < 1e-6)
    # exactly the two excluded lines are lost; nothing is reassigned to a neighbour
    assert len(kept) == len(all_peaks) - 2
    assert set(np.round(kept["ref_line"], 6)) == set(np.round(all_peaks["ref_line"], 6)) - set(
        np.round(excluded_cm1, 6)
    )


def test_fit_neon_peaks_unmatched_exclude_warns():
    with pytest.warns(UserWarning, match="700"):
        fit_neon_peaks(_synthetic_neon(), LASER, exclude_lines=[700.0])
