"""The laser zeroing and the peak matching take the same point of the Si peak: its maximum."""
import numpy as np
import pytest
from lmfit.models import GaussianModel, Pearson4Model, SkewedGaussianModel, SkewedVoigtModel

from ramanchada2.misc.types.fit_peaks_result import FitPeaksResult
from ramanchada2.protocols.calibration.xcalibration import LazerZeroingComponent, match_peaks4analysis
from ramanchada2.spectrum import Spectrum

SI = 520.45
LASER = 785
FIND_KW = dict(wlen=200, width=1)
# peaks on the Raman shift axis; the maximum of the Pearson4 one is away from `center`
PEAKS = {
    "Gaussian": (GaussianModel, dict(sigma=4)),
    "Pearson4": (Pearson4Model, dict(sigma=8, expon=2.5, skew=-2)),
}


@pytest.mark.parametrize("profile", PEAKS)
def test_zeroing_and_matching_agree(profile):
    model, params = PEAKS[profile]
    shift = np.arange(420, 620, 0.5)
    y = model().eval(x=shift, amplitude=20000, center=517, **params)
    y = y + 10 + np.random.default_rng(0).normal(0, 1, shift.size)
    spe_nm = Spectrum(x=1e7/(1e7/LASER - shift), y=y)

    zeroing = LazerZeroingComponent(LASER, spe_nm, profile=profile)
    zeroing.derive_model(find_kw=dict(prominence=200, **FIND_KW))
    calibrated = zeroing.process(spe_nm)

    # the top of the peak in the data, not of a fit
    top = calibrated.y > 0.8*calibrated.y.max()
    top_x = calibrated.x[top]
    parabola = np.polyfit(top_x - SI, calibrated.y[top], 4)
    fine = np.linspace(top_x.min(), top_x.max(), 20001)
    assert fine[np.argmax(np.polyval(parabola, fine - SI))] == pytest.approx(SI, abs=0.2)

    matched = match_peaks4analysis(
        spectra=[calibrated], ref={SI: 1}, spe_units="cm-1", find_kw=dict(prominence=200, **FIND_KW),
        fit_peaks_kw={}, profile=profile, should_fit=True, match_method="argmin2d", stages=["calibrated"])
    assert len(matched) == 1
    assert matched["spe"].iloc[0] == pytest.approx(SI, abs=0.1)


def test_position_amplitude_without_threshold_follows_the_fit_table():
    x = np.arange(400, 700, 0.5)
    groups = []
    for center in (450, 517, 600):
        peak = SkewedVoigtModel(prefix="p0_") + SkewedGaussianModel(prefix="p1_")
        params = peak.make_params(
            p0_amplitude=10000, p0_center=center, p0_sigma=3, p0_gamma=2, p0_skew=1,
            p1_amplitude=5000, p1_center=center + 40, p1_sigma=6, p1_gamma=2)
        groups.append(peak.fit(peak.eval(params, x=x) + np.sin(x), params, x=x))
    groups[1].params["p0_center"].stderr = None
    groups[1].covar = None  # a fit without error estimates
    res = FitPeaksResult(groups)
    df = res.to_dataframe_peaks()
    pos, amp = res.position_amplitude(threshold=None)
    assert list(amp) == list(df["amplitude"])
    assert (pos - df["center"] > 1).all()
    assert res.position_amplitude(threshold=0.5).shape == (2, 4)
