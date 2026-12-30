import subprocess
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from ramanchada2.misc import constants as rc2const  # noqa: E402
from ramanchada2.misc import plot_style  # noqa: E402
from ramanchada2.misc.plot_style import COLORS, PALETTE  # noqa: E402
from ramanchada2.protocols.calibration.interpolators import (  # noqa: E402
    CustomCubicSplineInterpolator, CustomPChipInterpolator, CustomPolyInterpolator)
from ramanchada2.protocols.calibration.qmatch import diagnose_matching  # noqa: E402
from ramanchada2.protocols.calibration.xcalibration import XCalibrationComponent  # noqa: E402
from ramanchada2.protocols.calibration.ycalibration import YCalibrationCertificate  # noqa: E402
from ramanchada2.spectrum import Spectrum  # noqa: E402

X = np.array([540., 585., 610., 640.])


@pytest.fixture(autouse=True)
def close_figs():
    yield
    plt.close("all")


@pytest.fixture
def spe():
    x = np.linspace(470, 570, 200)
    return Spectrum(x=x, y=1000*np.exp(-((x - 520)/4)**2) + 1)


def fit(spe):
    return spe.fit_peak_multimodel(profile="Gaussian", candidates=spe.find_peak_multipeak(prominence=100, wlen=100))


def neon_component(spe):
    component = XCalibrationComponent(532, spe, {540.: 1., 585.: 5., 640.: 3.}, spe_units="nm")
    component.spe_pos_dict = {539.: 10., 584.: 50., 639.: 30.}
    return component


def test_import_does_not_change_the_matplotlib_settings():
    code = ("import matplotlib as mpl; before = dict(mpl.rcParams); import ramanchada2.spectrum, "
            "ramanchada2.protocols.calibration.calibration_model, ramanchada2.protocols.twinning; "
            "changed = [k for k in before if k != 'backend' and before[k] != mpl.rcParams[k]]; "
            "assert not changed, changed")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_new_figure_has_the_style_and_the_settings_are_restored(spe):
    before = dict(plt.rcParams)
    ax = spe.plot(label="a")
    ax.figure.canvas.draw()
    assert dict(plt.rcParams) == before
    assert ax.lines[0].get_color() == PALETTE[0]
    assert not ax.spines["top"].get_visible()
    assert not ax.get_legend().get_frame_on()
    # ticks are created when the figure is drawn, after the style context
    assert {t.get_fontsize() for t in ax.get_xticklabels()} == {8}
    # drawn into axes made by ramanchada2: the same style
    fit(spe).plot(ax=ax, label="fit")
    assert not ax.get_legend().get_frame_on()


def test_axes_of_the_caller_keep_their_style(spe):
    with plt.rc_context({"font.size": 17, "legend.frameon": True}):
        fig, ax = plt.subplots()
        spe.plot(ax=ax, label="a")
        neon_component(spe).plot(ax=[ax])
        assert ax.spines["top"].get_visible()
        assert ax.xaxis.label.get_fontsize() == 17
        assert ax.get_legend().get_frame_on()


def test_apply_style_sets_the_session():
    with plt.rc_context():
        plot_style.apply_style()
        assert plt.rcParams["axes.prop_cycle"].by_key()["color"] == PALETTE


def test_fit_is_one_color_with_one_legend_entry():
    x = np.linspace(0, 400, 800)
    spe = Spectrum(x=x, y=sum(1000*np.exp(-((x - c)/4)**2) for c in (100, 300)) + 1)
    res = fit(spe)
    assert len(res) == 2
    ax = res.plot(label="fit")
    assert {line.get_color() for line in ax.lines} == {COLORS["fit"]}
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["fit"]
    assert fit(spe).plot().get_legend() is None
    assert res.plot(color="green").lines[0].get_color() == "green"


@pytest.mark.parametrize("cls, kwargs", [
    (CustomPChipInterpolator, {}), (CustomPChipInterpolator, dict(inverse=True)),
    (CustomPolyInterpolator, {}), (CustomPolyInterpolator, dict(inverse=True)),
    (CustomCubicSplineInterpolator, {})])
def test_calibration_curve_shows_the_matched_peaks(cls, kwargs):
    fig, ax = plt.subplots()
    cls(X, X + 0.5, **kwargs).plot(ax)
    # not the dense grid of the inverse interpolators
    np.testing.assert_allclose(ax.collections[0].get_offsets()[:, 0], X)


def test_neon_plot_names_the_peaks_once(spe):
    axes = neon_component(spe).plot()
    ax = axes[0]
    assert ax.get_legend() is None
    assert [t.get_text() for t in ax.texts] == [
        "Neon peaks (measured), 539.0–639.0 nm", "Reference peaks, 540.0–640.0 nm"]
    assert ax.get_xlabel() == "Position / nm"


def stems(ax):
    """{(marker, is hollow, is reference): {position: height}}"""
    ret = {}
    for line in ax.lines:
        x, y = line.get_data()
        if line.get_marker() in ("o", "x"):
            key = line.get_marker(), line.get_markerfacecolor() == "white", y[0] < 0
            ret.setdefault(key, {}).update(zip(x, y))
    return ret


def test_neon_plot_has_the_intensities_and_the_match_status(spe):
    ref = {line: 1. for line in (585.24878, 603., 614.30627, 640.2248)}
    ref[602.99968] = ref.pop(603.)
    component = XCalibrationComponent(532, spe, ref, spe_units="nm")
    component.spe_pos_dict = {584.: 50., 602.: 5., 613.: 20., 620.: 10.}
    component.matched_peaks = pd.DataFrame(dict(
        spe=[584., 602., 613.], reference=[585.24878, 602.99968, 614.30627], inlier_mask=[True, False, True]))
    drawn = stems(component.plot()[0])
    # measured: relative to the strongest, the weakest is not at 0
    assert drawn["o", False, False] == pytest.approx({584.: 1, 613.: 0.4})
    assert drawn["x", False, False] == pytest.approx({602.: 0.1})
    assert drawn["o", True, False] == pytest.approx({620.: 0.2})
    # reference: 200, 100, 100, 200 of the table
    assert drawn["o", False, True] == pytest.approx({585.24878: -1, 614.30627: -0.5})
    assert drawn["x", False, True] == pytest.approx({602.99968: -0.5})
    assert drawn["o", True, True] == pytest.approx({640.2248: -1})
    # the matching still gets equal intensities
    assert set(component.ref.values()) == {1.}


@pytest.mark.parametrize("wl", list(rc2const.NEON_WL))
def test_all_neon_reference_lines_have_an_intensity(spe, wl):
    assert set(rc2const.NEON_WL[wl].values()) == {1.}
    component = XCalibrationComponent(wl, spe, rc2const.NEON_WL[wl], spe_units="nm")
    assert list(component._reference_intensities()) == [rc2const.NEON_INTENSITY[k] for k in rc2const.NEON_WL[wl]]


def test_given_reference_intensities_are_kept(spe):
    assert list(neon_component(spe)._reference_intensities()) == [1, 5, 3]
    other = XCalibrationComponent(532, spe, {281.26: 1, 1085.91: 1}, ref_units="cm-1", spe_units="cm-1")
    assert list(other._reference_intensities()) == [1, 1]


def test_certificate_labels():
    ax = YCalibrationCertificate.load(785, "NIST785_SRM2241").plot()
    assert ax.get_xlabel() == "Raman shift / cm⁻¹"


def test_diagnose_matching_labels_the_target_line(tmp_path):
    out = tmp_path / "diagnosis.png"
    fig = diagnose_matching(X - 1, X, target_ref=585., output_file=str(out))
    assert out.exists()
    assert "585.0 nm" in [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
