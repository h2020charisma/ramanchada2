import numpy as np
import pytest

import ramanchada2 as rc2


@pytest.mark.parametrize('n', [100, 101, 1000, 1001])
def test_convolve_does_not_shift_peak(n):
    x = np.arange(n, dtype=float)
    spe = rc2.spectrum.from_delta_lines({50.0: 1.0}, xaxis=x)
    assert x[np.argmax(spe.y)] == 50.0

    out = spe.convolve('gaussian', sigma=3)

    assert x[np.argmax(out.y)] == 50.0


@pytest.mark.parametrize('n', [101, 1001])
def test_convolve_odd_length_unchanged(n):
    # for odd lengths the kernel must be identical to the former formula
    x = np.arange(n, dtype=float)
    spe = rc2.spectrum.from_delta_lines({50.0: 1.0}, xaxis=x)
    out = spe.convolve('gaussian', sigma=3)

    old_x = np.arange(-(n-1)//2, (n+1)//2, dtype=float)
    new_x = np.arange(n, dtype=float) - (n-1)//2
    np.testing.assert_array_equal(old_x, new_x)

    kernel = np.exp(-old_x**2 / (2 * 3.**2)) / (np.sqrt(2 * np.pi) * 3.)
    expected = np.convolve(spe.y, kernel, mode='same')
    np.testing.assert_allclose(out.y, expected, atol=1e-12)
