import numpy as np

import ramanchada2 as rc2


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
