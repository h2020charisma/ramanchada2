"""660 nm laser support: NEON_WL[660] and its use in the calibration model.

Synthetic spectra (delta lines convolved with a Gaussian) keep the test fast.
"""

import numpy as np

import ramanchada2 as rc2
import ramanchada2.misc.constants as rc2const
from ramanchada2.misc.utils.ramanshift_to_wavelength import abs_nm_to_shift_cm_1
from ramanchada2.protocols.calibration.calibration_model import CalibrationModel

LASER = 660
_WINDOW = (250.0, 1800.0)  # cm-1, a few neon lines are enough
_SEED = 1


def _synthetic_neon():
    lines_cm1 = abs_nm_to_shift_cm_1(np.array(list(rc2const.NEON_WL[LASER])), LASER)
    lines_cm1 = lines_cm1[(lines_cm1 > _WINDOW[0] + 20) & (lines_cm1 < _WINDOW[1] - 20)]
    xaxis = np.linspace(*_WINDOW, 1600)
    spe = rc2.spectrum.from_delta_lines(dict(zip(lines_cm1, [1000.0] * len(lines_cm1))), xaxis=xaxis)
    return spe.convolve("gaussian", sigma=3).add_gaussian_noise(0.02, rng_seed=_SEED)


def _synthetic_si():
    xaxis = np.linspace(500, 540, 100)
    spe = rc2.spectrum.from_delta_lines({520.45: 1000.0}, xaxis=xaxis).convolve("gaussian", sigma=3)
    return spe.add_gaussian_noise(0.02, rng_seed=_SEED)


def test_neon_wl_660_defined():
    assert 660 in rc2const.NEON_WL
    assert rc2const.NEON_WL[660] is rc2const.neon_wl_660_nist_dict
    assert len(rc2const.NEON_WL[660]) > 10


def test_factory_accepts_laser_660():
    calmodel = CalibrationModel.calibration_model_factory(
        LASER,
        _synthetic_neon(),
        _synthetic_si(),
        find_kw={"wlen": 100, "width": 1},
        interpolator_method="pchip",
        si_profile="Gaussian",
    )
    assert calmodel.laser_wl == LASER
    assert len(calmodel.components) == 2
    xcal = calmodel.components[0]
    assert len(xcal.ref) == len(rc2const.NEON_WL[LASER])
    assert len(xcal.matched_peaks) >= 4


def test_derive_model_x_accepts_laser_660():
    calmodel = CalibrationModel(LASER)
    model_neon, _ = calmodel.derive_model_x(
        _synthetic_neon(),
        "cm-1",
        None,
        "nm",
        _synthetic_si(),
        find_kw={"wlen": 100, "width": 1},
        interpolator_method="pchip",
    )
    assert len(calmodel.components) == 2
    assert len(model_neon.ref) == len(rc2const.NEON_WL[LASER])
