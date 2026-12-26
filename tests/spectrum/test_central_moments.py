import numpy as np
import pytest

import ramanchada2 as rc2

SHAPES = {
    # name: (profile, skewness, kurtosis)
    'gaussian': (lambda t: np.exp(-t**2/2), 0, 3),
    'exponential': (lambda t: np.where(t >= 0, np.exp(-np.clip(t, 0, None)), 0), 2, 9),
    'triangle': (lambda t: np.clip(1 - np.abs(t), 0, None), 0, 2.4),
}


def _gaussian_spectrum(mu=0.0, sigma=1.0):
    x = np.linspace(mu - 10 * sigma, mu + 10 * sigma, 20001)
    y = np.exp(-0.5 * ((x - mu) / sigma) ** 2)
    return rc2.spectrum.Spectrum(x=x, y=y)


def test_central_moments_normalize_gaussian():
    # Standardized moments of a Gaussian: skewness (3rd) = 0, kurtosis (4th) = 3.
    spe = _gaussian_spectrum(mu=5.0, sigma=2.0)

    m1, m2, m3, m4 = spe.central_moments(moments=[1, 2, 3, 4], normalize=True)
    assert np.isclose(m1, 5.0, rtol=1e-4)
    assert np.isclose(m2, 4.0, rtol=1e-4)  # variance = sigma^2
    assert np.isclose(m3, 0.0, atol=1e-6)
    assert np.isclose(m4, 3.0, rtol=1e-4)


def test_central_moments_unnormalized_gaussian():
    # Raw central moments of N(mu, sigma^2): m4 = 3 * sigma^4.
    spe = _gaussian_spectrum(mu=0.0, sigma=2.0)

    m1, m2, m3, m4 = spe.central_moments(moments=[1, 2, 3, 4], normalize=False)
    assert np.isclose(m1, 0.0, atol=1e-8)
    assert np.isclose(m2, 4.0, rtol=1e-4)
    assert np.isclose(m3, 0.0, atol=1e-6)
    assert np.isclose(m4, 3 * 2.0 ** 4, rtol=1e-4)


@pytest.mark.parametrize('scale', [0.5, 1, 2, 10, 50])
@pytest.mark.parametrize('shape', SHAPES)
def test_normalized_moments_do_not_depend_on_width(shape, scale):
    profile, skewness, kurtosis = SHAPES[shape]
    x = np.linspace(-40, 40, 80001)*scale
    spe = rc2.spectrum.Spectrum(x=x, y=profile(x/scale))
    skew, kurt = spe.central_moments(moments=[3, 4], normalize=True)
    assert skew == pytest.approx(skewness, abs=5e-3)
    assert kurt == pytest.approx(kurtosis, abs=2e-2)
