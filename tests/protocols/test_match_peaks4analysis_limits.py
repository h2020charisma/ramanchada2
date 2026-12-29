#!/usr/bin/env python3
"""``match_peaks4analysis``: per-spectrum prominence (``prominence_coeff``) and
``max_distance`` of a reference-peak pair (both optional, default ``None`` = unchanged)."""
import numpy as np
import pandas as pd
import pytest

from ramanchada2.protocols.calibration.xcalibration import (
    _noise_mad_finite,
    fit_peaks,
    match_peaks4analysis,
)
from ramanchada2.spectrum import Spectrum

BANDS = [200.0, 350.0, 500.0, 650.0, 800.0]
FIND_KW = {"wlen": 100, "width": 1}
SHIFTED_WITH_EXTRA = [205.0, 355.0, 505.0, 655.0, 840.0]


def _noisy_spectrum(bands=BANDS, seed=12345, noise=1.0, ampl=100.0):
    x = np.linspace(100, 1000, 1801)
    y = np.zeros_like(x)
    for c in bands:
        y += ampl * np.exp(-0.5 * ((x - c) / 3.0) ** 2)
    y += np.random.default_rng(seed).normal(0, noise, size=x.shape)
    return Spectrum(x=x, y=y)


def _n_candidates(spe, **kw):
    _, pos = fit_peaks(spe, FIND_KW, {}, should_fit=False, **kw)
    return len(pos)


def test_prominence_coeff_reduces_candidates_to_real_peaks():
    spe = _noisy_spectrum()
    n_default = _n_candidates(spe)
    n_coeff = _n_candidates(spe, prominence_coeff=10)
    assert n_default > 3 * len(BANDS), n_default
    assert len(BANDS) <= n_coeff <= len(BANDS) + 2, n_coeff
    assert n_coeff < n_default


def test_prominence_coeff_per_spectrum_scale():
    """The same coefficient follows the scale of the spectrum actually searched."""
    spe = _noisy_spectrum()
    spe_scaled = Spectrum(x=spe.x, y=spe.y * 1000)
    assert _n_candidates(spe_scaled, prominence_coeff=10) == _n_candidates(spe, prominence_coeff=10)


def test_prominence_coeff_ignores_non_finite():
    spe = _noisy_spectrum()
    y = spe.y.copy()
    y[[5, 700]] = np.nan
    spe_nan = Spectrum(x=spe.x, y=y)
    # y_noise_MAD() is NaN here; the finite samples must be used instead
    assert np.isnan(spe_nan.y_noise_MAD())
    noise = _noise_mad_finite(spe_nan)
    assert np.isfinite(noise)
    assert noise == pytest.approx(spe.y_noise_MAD(), rel=0.05)


def test_explicit_prominence_wins_over_coeff():
    spe = _noisy_spectrum()
    find_kw = {**FIND_KW, "prominence": 1e6}  # nothing can be that prominent
    # candidates fall back to nothing / the coefficient would have found the real bands
    assert _n_candidates(spe, prominence_coeff=10) >= len(BANDS)
    cand = spe.find_peak_multipeak(**{**find_kw, "sharpening": None})
    assert len(cand.get_pos_ampl_dict()) == 0
    # fit_peaks must not replace the explicit value: the caller's dict is untouched
    # and a finite-prominence explicit value gives the same result with or without the coefficient
    find_kw = {**FIND_KW, "prominence": 30}
    _, pos_explicit = fit_peaks(spe, find_kw, {}, should_fit=False)
    _, pos_both = fit_peaks(spe, find_kw, {}, should_fit=False, prominence_coeff=1000)
    assert pos_both == pos_explicit
    assert find_kw["prominence"] == 30


def test_defaults_unchanged():
    spe = _noisy_spectrum()
    ref = {c + 0.3: 1 for c in BANDS}
    kw = dict(ref=ref, spe_units="cm-1", find_kw=dict(FIND_KW, prominence=10),
              should_fit=False, fit_peaks_kw={})
    base = match_peaks4analysis([spe], **kw)
    explicit = match_peaks4analysis([spe], **kw, prominence_coeff=None, max_distance=None)
    pd.testing.assert_frame_equal(base, explicit)


def test_max_distance_marks_far_pairs_outliers():
    # the reference at 800 has no peak; the only free peak is an unrelated one at 840,
    # and the other bands are miscalibrated by ~5, so the pair is not dropped by the median limit
    bands = SHIFTED_WITH_EXTRA
    spe = _noisy_spectrum(bands=bands)
    ref = {c + 0.3: 1 for c in BANDS}
    kw = dict(ref=ref, spe_units="cm-1", find_kw=FIND_KW, should_fit=False,
              fit_peaks_kw={}, prominence_coeff=10)
    base = match_peaks4analysis([spe], **kw)
    far = (base["spe"] - base["reference"]).abs() > 20
    assert far.any(), base.to_string()

    assert base.loc[far, "inlier_mask"].all(), "scenario: the wrong pair is accepted without max_distance"

    limited = match_peaks4analysis([spe], **kw, max_distance=20)
    assert len(limited) == len(base)  # no row is removed
    far_l = (limited["spe"] - limited["reference"]).abs() > 20
    assert far_l.any()
    assert not limited.loc[far_l, "inlier_mask"].any()
    # close pairs are untouched
    assert (limited.loc[~far_l, "inlier_mask"] == base.loc[~far, "inlier_mask"]).all()
    assert limited["inlier_mask"].dtype == bool


@pytest.mark.parametrize("match_method", ["qargmin2d", "argmin2d"])
def test_max_distance_methods(match_method):
    bands = SHIFTED_WITH_EXTRA
    spe = _noisy_spectrum(bands=bands)
    ref = {c + 0.3: 1 for c in BANDS}
    df = match_peaks4analysis(
        [spe], ref=ref, spe_units="cm-1", find_kw=FIND_KW, should_fit=False, fit_peaks_kw={},
        prominence_coeff=10, match_method=match_method, max_distance=20)
    far = (df["spe"] - df["reference"]).abs() > 20
    assert far.any(), df.to_string()
    assert not df.loc[far, "inlier_mask"].any()
