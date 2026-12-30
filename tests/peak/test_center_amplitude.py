import numpy as np
import pytest
from lmfit.models import Pearson4Model, SkewedGaussianModel, SkewedVoigtModel

import ramanchada2 as rc2
from ramanchada2.misc.types.fit_peaks_result import (FitPeaksResult,
                                                     _maximum_with_stderr,
                                                     make_unfitted_group)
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


SKEWED = {
    'Skewed Gaussian': (SkewedGaussianModel, dict(amplitude=10000, center=CENTER, sigma=6, gamma=2)),
    'Skewed Voigt': (SkewedVoigtModel, dict(amplitude=10000, center=CENTER, sigma=3, gamma=2, skew=1)),
}


@pytest.mark.parametrize('profile', SKEWED)
def test_maximum_of_the_skewed_profiles(profile):
    model, params = SKEWED[profile]
    x = np.arange(470, 570, 0.5)
    y = model().eval(x=x, **params)
    fine = np.arange(500, 540, 1e-4)
    maximum = fine[np.argmax(model().eval(x=fine, **params))]
    assert maximum - CENTER > 1

    rng = np.random.default_rng(0)
    found, stderrs = [], []
    for _ in range(12):
        # fitted by lmfit directly: the test is about the maximum, not about the initial guess
        peak = model(prefix='p0_')
        start = peak.make_params(**{k: v if k == 'center' else 1.1*v for k, v in params.items()})
        res = FitPeaksResult([peak.fit(y + rng.normal(0, 5, x.size), start, x=x)])
        pos, amp = res.position_amplitude(threshold=0.5)
        assert amp[0] == res[0].params['p0_amplitude'].value
        found.append(pos[0])
        stderrs.append(_maximum_with_stderr(res[0], res[0].components[0])[1])
    assert np.mean(found) == pytest.approx(maximum, abs=0.05)
    # the propagated error is that of repeated measurements
    assert 0.4 < np.mean(stderrs)/np.std(found, ddof=1) < 2.5


@pytest.mark.parametrize('profile, skew', [('Skewed Gaussian', 'gamma'), ('Skewed Voigt', 'skew')])
def test_maximum_without_skew_is_the_center(profile, skew):
    model, params = SKEWED[profile]
    params = {**params, skew: 0}
    x = np.arange(470, 570, 0.5)
    y = model().eval(x=x, **params) + np.random.default_rng(0).normal(0, 5, x.size)
    peak = model(prefix='p0_')
    start = peak.make_params(**params)
    start['p0_' + skew].set(vary=False)
    res = FitPeaksResult([peak.fit(y, start, x=x)])
    center = res[0].params['p0_center']
    value, stderr = _maximum_with_stderr(res[0], res[0].components[0])
    assert value == center.value
    assert stderr == pytest.approx(center.stderr)
    assert res.position_amplitude(threshold=0.5)[0][0] == center.value


@pytest.mark.parametrize('model, params', [
    *SKEWED.values(), (Pearson4Model, dict(amplitude=10000, center=CENTER, sigma=8, expon=2.5, skew=-2))])
def test_position_amplitude_of_unfitted_and_restored_results(model, params):
    x = np.arange(470, 570, 0.5)
    peak = model(prefix='p0_')
    start = peak.make_params(**params)
    group = peak.fit(peak.eval(start, x=x) + np.random.default_rng(0).normal(0, 5, x.size), start, x=x)
    expected = FitPeaksResult([group]).position_amplitude(threshold=0.5)
    assert expected.shape == (2, 1)
    with_unfitted = FitPeaksResult([make_unfitted_group(), group])
    np.testing.assert_array_equal(with_unfitted.position_amplitude(threshold=0.5), expected)
    restored = FitPeaksResult.loads(with_unfitted.dumps())
    np.testing.assert_allclose(restored.position_amplitude(threshold=0.5), expected, rtol=1e-6)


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
