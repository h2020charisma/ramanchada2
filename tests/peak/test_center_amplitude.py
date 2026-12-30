import numpy as np
import pytest
from lmfit.models import Pearson4Model

import ramanchada2 as rc2
from ramanchada2.misc.types.peak_candidates import ListPeakCandidateMultiModel
from ramanchada2.protocols.calibration.xcalibration import fit_peaks

CENTER = 520


@pytest.fixture(scope='module')
def skewed():
    x = np.arange(470, 570, 0.5)
    y = Pearson4Model().eval(x=x, amplitude=10000, center=CENTER, sigma=4, expon=2, skew=1.5)
    y = y + np.random.default_rng(0).normal(0, 1, x.size)
    return rc2.spectrum.Spectrum(x=x, y=y)


def fit(spe, profile):
    group = dict(peaks=[dict(amplitude=1000, position=519, sigma=4)], boundaries=(475, 565))
    return spe.fit_peak_multimodel(profile=profile, candidates=ListPeakCandidateMultiModel(root=[group]))


def test_position_amplitude_gives_the_peak_maximum(skewed):
    res = fit(skewed, 'Pearson4')
    pos, amp = res.position_amplitude(threshold=0.5)
    params = res[0].params
    assert len(pos) == 1
    assert pos[0] == params['p0_position'].value
    assert amp[0] == params['p0_amplitude'].value
    # the maximum, expected at center - sigma*skew/(2*expon), not the center
    assert pos[0] == pytest.approx(CENTER - 4*1.5/(2*2), abs=0.1)
    assert params['p0_center'].value == pytest.approx(CENTER, abs=0.1)


def test_center_amplitude_gives_the_center(skewed):
    res = fit(skewed, 'Pearson4')
    pos, _ = res.center_amplitude(threshold=0.5)
    assert list(pos) == [res[0].params['p0_center'].value]


@pytest.mark.parametrize('profile', ['Gaussian', 'Lorentzian', 'Voigt'])
def test_other_profiles_give_the_center(skewed, profile):
    res = fit(skewed, profile)
    pos, _ = res.position_amplitude(threshold=10)
    assert 'p0_position' not in res[0].params
    assert pos[0] == res[0].params['p0_center'].value


def test_threshold_applies_to_the_position(skewed):
    res = fit(skewed, 'Pearson4')
    stderr = res[0].params['p0_position'].stderr
    assert res.position_amplitude(threshold=stderr*1.01).shape == (2, 1)
    assert res.position_amplitude(threshold=stderr*0.99).shape == (2, 0)


def test_boundaries_are_around_the_peak_maximum(skewed):
    res = fit(skewed, 'Pearson4')
    left, right = res.boundaries()[0]
    assert (left + right)/2 == pytest.approx(res[0].params['p0_position'].value)
    res = fit(skewed, 'Gaussian')
    left, right = res.boundaries()[0]
    assert (left + right)/2 == pytest.approx(res[0].params['p0_center'].value)


def test_protocol_fit_peaks_uses_the_same_position(skewed):
    fit_res, positions = fit_peaks(skewed, dict(wlen=100, width=1), {}, profile='Pearson4', prominence_coeff=20)
    peaks = fit_res.to_dataframe_peaks()
    assert list(positions) == pytest.approx(list(peaks['position']))
