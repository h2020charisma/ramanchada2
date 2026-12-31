import json
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from ramanchada2.misc import constants as rc2const  # noqa: E402
from ramanchada2.misc.plot_style import COLORS  # noqa: E402
from ramanchada2.protocols.calibration import (  # noqa: E402
    CalibrationModel, CertificatesDict, XCalibrationComponent, YCalibrationComponent)
from ramanchada2.protocols.calibration import figures  # noqa: E402
from ramanchada2.protocols.calibration.interpolators import get_interpolator  # noqa: E402
from ramanchada2.spectrum import Spectrum, from_test_spe  # noqa: E402

BWTEK = dict(provider=["ICV"], device=["BWtek"], OP=["100"], laser_wl=["785"])


@pytest.fixture(autouse=True)
def close_figs():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def silicon():
    return from_test_spe(sample=["S0B"], **BWTEK).trim_axes(method="x-axis", boundaries=(470, 570))


@pytest.fixture(scope="module")
def calmodel(silicon):
    neon = from_test_spe(sample=["Neon"], **BWTEK)
    neon = neon.trim_axes(method="x-axis", boundaries=(100, max(neon.x))).subtract_baseline_rc1_snip(niter=40)
    return CalibrationModel.calibration_model_factory(
        785, neon, silicon, neon_wl=rc2const.NEON_WL[785], find_kw={"wlen": 200, "width": 1}, should_fit=False,
        interpolator_method="polyinverse")


@pytest.fixture(scope="module")
def ycal():
    return YCalibrationComponent(785, from_test_spe(sample=["NIST785_SRM2241"], **BWTEK),
                                 CertificatesDict().get(785, "NIST785_SRM2241"))


def made(spe_units="nm", outlier=False, model="polyinverse"):
    """Component with pairs shifted by 0.5 nm, without a spectrum."""
    reference = np.array([585.24878, 602.99968, 614.30627, 640.2248])
    x = np.array([100., 400., 600., 1000.]) if spe_units == "pixel" else reference - 0.5
    spe = Spectrum(x=np.arange(10.), y=np.ones(10))
    component = XCalibrationComponent(532, spe, {r: 1. for r in reference}, spe_units=spe_units)
    component.spe_pos_dict = {p: 10.*(i + 1) for i, p in enumerate(x)}
    mask = np.array([True, not outlier, True, True])
    component.matched_peaks = pd.DataFrame(dict(spe=x, reference=reference, inlier_mask=mask))
    if outlier:
        component.matched_peaks.loc[1, "spe"] += 2
    component.model = 0.5
    if model != "offset":
        component.model = get_interpolator(x[mask], reference[mask], interpolator_method=model)
    component.model_units = "nm"
    return component


def line_data(ax, label):
    return next(line for line in ax.lines if line.get_label() == label).get_data()


def test_model_plot_returns_the_main_axes(calmodel):
    # used by applications as ax.get_figure(), ax.grid(...)
    ax = calmodel.plot()
    assert isinstance(ax, plt.Axes)
    assert ax.get_xlabel() == "Neon peaks (measured) / nm"
    assert {a.get_title().split(":")[0] for a in ax.figure.axes[1:]} == {"Correction", "Residuals"}


def test_model_plot_with_the_silicon_band(calmodel, silicon):
    before = silicon.y.copy()
    ax = calmodel.plot(spe_sil=silicon, title="a title")
    fig = ax.figure
    assert fig.get_suptitle() == "a title"
    assert len(fig.axes) == 4
    zero_nm = calmodel.components[1].model
    assert f"Si {zero_nm:.3f} nm" in [t.get_text() for t in ax.texts]
    panel = next(a for a in fig.axes if a.get_xlabel() == "Raman shift / cm⁻¹")
    x, y = line_data(panel, "after calibration")
    assert x[np.argmax(y)] == pytest.approx(520.45, abs=2)
    np.testing.assert_array_equal(silicon.y, before)


def test_model_plot_in_the_axes_of_the_caller(calmodel):
    fig, axes = plt.subplots(2, 1)
    assert calmodel.plot(ax=axes[0]) is axes[0]
    assert len(fig.axes) == 2
    assert axes[0].has_data() and not axes[1].has_data()


def test_plot_of_an_empty_model():
    assert isinstance(CalibrationModel(785).plot(), plt.Axes)


def test_component_plot_returns_all_axes(calmodel):
    axes = calmodel.components[0].plot()
    assert isinstance(axes, np.ndarray) and len(axes) == 3


@pytest.mark.parametrize("model", ["poly", "polyinverse", "pchip", "pchipinverse", "rbfinverse", "offset"])
def test_correction_and_residuals_of_each_interpolator(model):
    axes = figures.plot_x_calibration(made(model=model))
    label = "calibration curve" if model in ("pchip", "pchipinverse", "rbfinverse", "offset") else None
    label = label or next(la for la in axes["correction"].get_legend_handles_labels()[1] if "degree" in la)
    np.testing.assert_allclose(line_data(axes["correction"], label)[1], 0.5, atol=0.06)
    assert "RMS 0.00" in axes["residuals"].get_title()


def test_rejected_pair_is_not_in_the_residual_scale():
    axes = figures.plot_x_calibration(made(outlier=True))
    assert "3 pairs used\n1 rejected outside the scale" in axes["residuals"].get_title()
    crosses = [line for line in axes["correction"].lines if line.get_marker() == "x"]
    assert np.concatenate([line.get_ydata() for line in crosses]) == pytest.approx([-1.5])


def test_extrapolation_is_dashed_on_request():
    component = made()
    component.ref[700.] = 1.
    labels = figures.plot_x_calibration(component)["correction"].get_legend_handles_labels()[1]
    assert "extrapolated" in labels
    axes = figures.plot_x_calibration(component, dashed_extrapolation=False)
    assert "extrapolated" not in axes["correction"].get_legend_handles_labels()[1]


def test_non_monotonic_curve_is_reported():
    component = made()
    component.model = lambda x: np.where(x < 600, x, x - 5)
    ax = figures.plot_x_calibration(component, title="[A]")["matches"]
    assert ax.figure.get_suptitle() == "[A]  Number of non-monotonic points: 1"


def test_pixel_axis_has_no_correction():
    axes = figures.plot_x_calibration(made(spe_units="pixel"))
    assert list(axes) == ["matches", "residuals"]
    assert axes["matches"].get_xlabel() == "Neon peaks (measured) / pixel"


def test_models_loaded_from_json_can_be_plotted(calmodel, ycal, silicon):
    loaded = CalibrationModel.from_dict(json.loads(json.dumps(calmodel.to_dict())))
    ax = loaded.plot(spe_sil=silicon)
    assert len(ax.figure.axes) == 4
    ax.figure.canvas.draw()
    loaded = YCalibrationComponent.from_dict(json.loads(json.dumps(ycal.to_dict())))
    axes = loaded.plot()
    assert "measured" not in axes[0].get_legend_handles_labels()[1]
    axes[0].figure.canvas.draw()


def test_intensity_factor(ycal):
    x = np.array([500., 1000., 1500.])
    factor = ycal.intensity_factor(x)
    np.testing.assert_allclose(factor, ycal.ref.Y(x) / ycal.model(x))
    assert ycal.intensity_factor(1000) == pytest.approx(factor[1])
    np.testing.assert_allclose(ycal.intensity_factor(x, relative_to=1000), factor / factor[1])
    # the factor that process() applies
    spe = Spectrum(x=x, y=np.ones(3))
    np.testing.assert_allclose(ycal.process(spe).y, factor)


def test_ycalibration_plot(ycal):
    axes = ycal.plot()
    assert len(axes) == 3
    labels = axes[0].get_legend_handles_labels()[1]
    assert labels == ["certified (SRM2241)", "measured", "fit, polynomial degree 5"]
    x, y = line_data(axes[2], "certified / fit")
    assert y[np.argmin(np.abs(x - 1000))] == pytest.approx(1, abs=0.01)


def test_ycalibration_plot_with_a_sample(ycal):
    pst = from_test_spe(sample=["PST"], **BWTEK)
    ax = ycal.plot(sample=pst)[3]
    before, after = (line_data(ax, f"{name} correction") for name in ("before", "after"))
    band = before[0][np.argmax(before[1])]
    assert f"band at {band:.0f} cm⁻¹" in ax.get_title(loc="left")
    assert after[1][np.argmin(np.abs(after[0] - band))] == pytest.approx(1, abs=0.01)
    ax = ycal.plot(sample=("PST", 1001, pst, ycal.process(pst)))[3]
    assert ax.get_title(loc="left").startswith("(c) PST, both normalized")


@pytest.mark.parametrize("end, empty", [(3300, False), (2000, True)])
def test_ch_bands_of_the_sample_are_enlarged(ycal, end, empty):
    x = np.arange(200., end)
    pst = Spectrum(x=x, y=sum(h * np.exp(-((x - c) / 5) ** 2) for c, h in ((1001, 100), (3054, 20))))
    axes = figures.plot_y_calibration(ycal, sample=("PST", 1001, pst, ycal.process(pst)))
    assert list(axes) == list(figures.Y_PANELS)
    whole, ch = axes["sample"], axes["zoom"]
    assert ch.get_title(loc="left") == "C–H bands"
    ch.figure.canvas.draw()
    assert ch.get_xlim() == figures.CH_BANDS
    assert ch.get_ylim() == whole.get_ylim()
    assert whole.get_xlim()[0] < 1001 and whole.get_legend() is not None and ch.get_legend() is None
    for name in ("before", "after"):
        x, y = line_data(ch, f"{name} correction")
        np.testing.assert_allclose(y, line_data(whole, f"{name} correction")[1])
        assert (x.max() < figures.CH_BANDS[0]) == empty


def test_enlarged_range_of_the_sample_is_a_parameter(ycal):
    pst = from_test_spe(sample=["PST"], **BWTEK)
    ax = ycal.plot(sample=pst, zoom=[1550, 1650])[-1]
    assert ax.get_xlim() == (1550, 1650)
    assert ax.get_title(loc="left") == "1550–1650 cm⁻¹"
    axes = figures.plot_y_calibration(ycal, sample=pst, zoom=None)
    assert list(axes) == ["standard", "deviation", "factor", "sample"]
    axes["sample"].figure.canvas.draw()
    assert axes["sample"].get_position().x1 == pytest.approx(axes["factor"].get_position().x1, abs=0.01)


def test_layout_with_a_wide_axis_of_the_factor():
    # the instrument loses all intensity at the end, so the factor goes up to 1000 and has wide labels
    certificate = CertificatesDict().get(785, "NIST785_SRM2241")
    x = np.linspace(200, 2950, 1000)
    y = certificate.Y(x) * np.clip(1 - x / 2850, 0, None)
    component = YCalibrationComponent(785, Spectrum(x=x, y=y), certificate)
    pst = Spectrum(x=x, y=np.exp(-((x - 1001) / 5) ** 2))
    axes = figures.plot_y_calibration(component, title="[A]", sample=("PST", 1001, pst, component.process(pst)))
    assert axes["factor"].get_ylim()[1] == 1000
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # "constrained_layout not applied"
        axes["factor"].figure.canvas.draw()


def test_ycalibration_plot_in_the_axes_of_the_caller(ycal):
    fig, axes = plt.subplots(1, 2)
    assert ycal.plot(ax=axes) is axes
    assert len(fig.axes) == 2 and not axes[1].has_data()


def test_ycalibration_with_an_interpolated_standard():
    x = np.linspace(200, 3500, 400)
    certificate = CertificatesDict().get(785, "NIST785_SRM2241")
    component = YCalibrationComponent(785, Spectrum(x=x, y=certificate.Y(x)), certificate, model_method="pchip")
    axes = component.plot()
    assert "no fit" in axes[1].texts[0].get_text()
    assert axes[2].get_legend_handles_labels()[1] == ["certified / measured"]
    assert axes[2].lines[0].get_color() == COLORS["fit"]
