"""Twinning with known answers: synthetic instruments with different lasers, exposures and sampling."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from ramanchada2.protocols.spectraframe import SpectraFrame  # noqa: E402
from ramanchada2.protocols.twinning import (  # noqa: E402
    NotEnoughPowers,
    NotTwinable,
    TwinningComponent,
    common_window,
    remove_baseline,
)
from ramanchada2.protocols.twinning_figures import (  # noqa: E402
    equation,
    instrument,
    plot_baseline,
    plot_harmonization,
)
from ramanchada2.spectrum import Spectrum  # noqa: E402

GROUPING = ["sample", "provider", "device", "device_id", "laser_wl", "laser_power_percent", "time_ms"]
PERCENTS = (20, 40, 60, 80, 100)
ALS = {"method": "als", "lam": 1e5, "p": 0.001}


def frame(provider, response, max_mW, percents=PERCENTS, time_ms=1000.0, step=1.0, background=0.0, seed=0,
          sample="TiO2", x_range=(60, 1500), replicates=2):
    """Bands at 144 and 638 cm-1; the intensity is response x laser power (mW) x time (s)."""
    rng = np.random.default_rng(seed)
    x = np.arange(*x_range, step)
    rows = []
    for percent in percents:
        for replicate in range(replicates):
            # the power meter differs slightly for each replicate
            power = max_mW * percent / 100 * (1 + 0.002 * replicate)
            bands = np.exp(-0.5 * ((x - 144) / 5) ** 2) + 0.5 * np.exp(-0.5 * ((x - 638) / 12) ** 2)
            y = response * power * time_ms / 1000 * (100 * bands + background * np.exp(-x / 900))
            rows.append({
                "sample": sample, "provider": provider, "device": "dev", "device_id": f"{provider} dev 785nm",
                "laser_wl": 785, "laser_power_percent": float(percent), "laser_power_mW": power,
                "time_ms": time_ms, "replicate": replicate,
                "spectrum": Spectrum(x=x, y=y + rng.normal(0, 0.5, len(x)))})
    return SpectraFrame.from_dataframe(pd.DataFrame(rows), {})


def component(twinned, reference, **kwargs):
    options = dict(boundaries=(50, 2000), grouping_cols=GROUPING, peak_prominence_coeff=10, power_pairing="order",
                   min_powers=5, baseline=ALS)
    options.update(kwargs)
    return TwinningComponent(twinned, reference, **options)


@pytest.fixture(scope="module")
def twinning():
    """Twinned instrument with half the response, half the laser power, twice the time, other sampling."""
    cmp = component(frame("T", 0.5, 25, time_ms=2000.0, step=2.0, seed=1), frame("R", 1, 50))
    cmp.derive_model()
    cmp.quality_factor(qhi_min=0.9)
    return cmp


@pytest.fixture(autouse=True)
def close_figs():
    yield
    plt.close("all")


def test_correction_factor_does_not_depend_on_the_laser_power(twinning):
    # the slope over the own power of the twinned instrument would give a factor of 1
    assert twinning.correction_factor == pytest.approx(2, rel=0.03)
    assert twinning.qhi_mean > 0.95
    assert twinning.qhi_passed is True


@pytest.mark.parametrize("options", [dict(), dict(baseline=ALS), dict(baseline={"method": "snip", "niter": 40})])
def test_correction_factor_with_the_default_pairing(options):
    grouping = [*GROUPING, "laser_power_mW"]
    cmp = TwinningComponent(frame("T", 0.5, 25, replicates=1, seed=1), frame("R", 1, 50, replicates=1),
                            grouping_cols=grouping, peak_prominence_coeff=10, **options)
    cmp.derive_model()
    assert cmp.correction_factor == pytest.approx(2, rel=0.03)


def test_measured_power_is_the_mean_of_the_replicates(twinning):
    np.testing.assert_allclose(twinning.reference["laser_power_mW"], 50 * np.array(PERCENTS) / 100 * 1.001)
    np.testing.assert_allclose(twinning.twinned["laser_power_mW_normalized"], twinning.reference["laser_power_mW"])


def test_other_band_and_strong_background():
    cmp = component(frame("T", 0.5, 25, background=300, seed=1), frame("R", 1, 50, background=30),
                    reference_band_nm=638)
    cmp.derive_model()
    assert cmp.correction_factor == pytest.approx(2, rel=0.05)


def test_pairing_by_order_uses_evenly_spread_powers():
    reference = frame("R", 1, 50, percents=(1, 10, 25, 50, 75, 90, 100))
    cmp = component(frame("T", 0.5, 25, percents=(100, 5, 80, 30, 55)), reference)
    assert cmp.paired_powers == ["1/5", "25/30", "50/55", "75/80", "100/100"]
    assert cmp.unpaired_reference_powers == [10, 90]
    assert cmp.unpaired_twinned_powers == []


def test_pairing_by_percent_with_a_tolerance():
    twinned = frame("T", 0.5, 25, percents=(10.2, 20, 30, 45, 60))
    cmp = component(twinned, frame("R", 1, 50, percents=(10, 20, 30, 40, 60)), power_pairing="percent",
                    power_tolerance=1, min_powers=4)
    assert cmp.paired_powers == [10, 20, 30, 60]
    assert (cmp.unpaired_reference_powers, cmp.unpaired_twinned_powers) == ([40], [45])
    with pytest.raises(NotEnoughPowers, match="4 paired laser powers, at least 5"):
        component(twinned, frame("R", 1, 50, percents=(10, 20, 30, 40, 60)), power_pairing="percent",
                  power_tolerance=1)


def test_longest_exposure_of_a_laser_power_is_used():
    twinned = SpectraFrame(pd.concat([frame("T", 0.5, 25), frame("T", 0.5, 25, percents=(20,), time_ms=3000.0)],
                                     ignore_index=True))
    cmp = component(twinned, frame("R", 1, 50))
    assert cmp.twinned["time_ms"].tolist() == [3000, 1000, 1000, 1000, 1000]


def test_different_number_of_powers_needs_a_pairing():
    with pytest.raises(NotTwinable, match="set power_pairing"):
        component(frame("T", 0.5, 25, percents=(20, 40)), frame("R", 1, 50), power_pairing=None)


def test_laser_power_has_to_be_known():
    twinned = frame("T", 0.5, 25)
    twinned["laser_power_mW"] = np.nan
    with pytest.raises(NotTwinable, match="No laser_power_mW > 0 for 5 laser powers of the twinned frame"):
        component(twinned, frame("R", 1, 50))


@pytest.mark.parametrize("options, message", [
    (dict(power_pairing="nearest"), "power_pairing"), (dict(baseline={"method": "line"}), "baseline method"),
    (dict(baseline={"lam": 1e5}), "baseline method")])
def test_invalid_options(options, message):
    with pytest.raises(ValueError, match=message):
        component(frame("T", 1, 25), frame("R", 1, 50), **options)


def test_failed_fit_is_not_used():
    twinned = frame("T", 0.5, 25)
    for index in twinned.index[twinned["laser_power_percent"] == 60]:
        spe = twinned.at[index, "spectrum"] * 1.0
        spe.y = np.zeros(len(spe.x))
        twinned.at[index, "spectrum"] = spe
    cmp = component(twinned, frame("R", 1, 50), min_powers=4, baseline=None)
    cmp.derive_model()
    assert cmp.correction_factor == pytest.approx(2, rel=0.03)
    assert cmp.summary()["n_powers"] == 4
    with pytest.raises(NotEnoughPowers, match="fitted for 4 laser powers, at least 5"):
        component(twinned, frame("R", 1, 50), baseline=None).derive_model()


def test_areas_are_over_the_common_range():
    cmp = component(frame("T", 0.5, 25, x_range=(100, 1200), step=2.0), frame("R", 1, 50))
    cmp.derive_model()
    assert cmp.window == (100, 1198)
    for spectra in (cmp.reference["spe_processed"], cmp.twinned["spe_processed"]):
        assert all(spe.x.min() >= 100 and spe.x.max() <= 1198 for spe in spectra)
    assert cmp.boundaries == (50, 2000)
    assert common_window((50, 900), cmp.reference, cmp.twinned) == (100, 900)


@pytest.mark.parametrize("options", [ALS, {"method": "snip", "niter": 40}])
@pytest.mark.parametrize("step", [0.5, 4.0])
def test_baseline_does_not_depend_on_the_sampling(options, step):
    data = frame("R", 1, 50, percents=(100,), background=50, step=step, replicates=1)
    before = data["spectrum"].iloc[0].y.copy()
    remove_baseline(data, options, source="spectrum", target="flat")
    spe = data["flat"].iloc[0]
    np.testing.assert_array_equal(data["spectrum"].iloc[0].y, before)
    far = (spe.x > 250) & (spe.x < 500)
    assert abs(np.median(spe.y[far])) < 60  # the background is about 1700 there
    assert spe.y[np.argmin(np.abs(spe.x - 144))] == pytest.approx(5000, rel=0.03)


def test_harmonize_another_sample(twinning):
    twinned = frame("T", 0.5, 25, percents=(50, 100), sample="APAP", seed=5)
    reference = frame("R", 1, 50, percents=(10, 80), sample="APAP", seed=6)
    table, harmonized, used = twinning.harmonize_sample(twinned, reference)
    assert used["laser_power_percent"].tolist() == [80]  # the one with the most light
    assert table["laser_power_mW_harmonized"].tolist() == pytest.approx([40.04, 40.04])
    assert (table["qhi"] > 0.95).all()
    assert harmonized["spectrum_harmonized"].iloc[0].y.max() == pytest.approx(4000, rel=0.03)
    fig = plot_harmonization(used, harmonized, twinning.correction_factor, "APAP")
    assert len(fig.axes) == 2
    assert "APAP before applying the CF" in fig.axes[0].get_title(loc="left")


def test_harmonize_another_sample_without_a_reference(twinning):
    table, harmonized, used = twinning.harmonize_sample(frame("T", 0.5, 25, percents=(50, 100), sample="APAP"))
    assert used is None
    assert table["qhi"].isna().all()
    # as measured by the reference instrument at 12.5 and 25 mW
    heights = [spe.y.max() for spe in harmonized["spectrum_harmonized"]]
    assert heights == pytest.approx([1250, 2500], rel=0.03)
    plot_harmonization(used, harmonized, twinning.correction_factor, "APAP").canvas.draw()


def test_enlarged_range_shows_the_highest_laser_power(twinning):
    fig = plot_harmonization(twinning.reference, twinning.twinned, twinning.correction_factor)
    upper, lower = fig.axes[0], fig.axes[2]
    assert len(upper.get_lines()) == 2 * len(PERCENTS)
    assert len({line.get_color() for line in upper.get_lines()}) == len(PERCENTS)
    solid, dashed = lower.get_lines()
    assert solid.get_color() != dashed.get_color()
    assert solid.get_ydata().max() == max(spe.y.max() for spe in twinning.reference["spe_processed"])
    assert solid.get_linestyle() == "-" and dashed.get_linestyle() == "--"
    fig.canvas.draw()
    panel, legend = lower.get_window_extent(), lower.get_legend().get_window_extent()
    assert legend.x0 > panel.x0 + 0.15 * panel.width  # the exponent of the axis is at the left


def test_harmonize_sample_requires_the_correction_factor():
    with pytest.raises(ValueError, match="derive_model"):
        component(frame("T", 1, 25), frame("R", 1, 50)).harmonize_sample(frame("T", 1, 25))


def test_validation_at_other_laser_powers(twinning):
    before = twinning.summary()
    result = twinning.validation_qhi(frame("T", 0.5, 25, percents=(30, 70), step=2.0, seed=7),
                                     frame("R", 1, 50, percents=(35, 75), seed=8), qhi_min=0.9)
    assert result["laser_power_percent_reference"].tolist() == [35, 75]
    assert result["laser_power_percent"].tolist() == [30, 70]
    assert twinning.validation_qhi_passed is True
    assert twinning.summary() == before


def test_summary(twinning):
    summary = twinning.summary()
    assert summary["correction_factor"] == pytest.approx(summary["slope_reference"] / summary["slope_twinned"])
    assert summary["slope_reference"] == pytest.approx(100, rel=0.03)
    assert summary["r2_reference"] > 0.99 and summary["r2_twinned"] > 0.99
    assert summary["qhi_min"] <= summary["qhi_mean"]
    assert summary["n_powers"] == 5
    assert summary["paired_powers"] == [f"{p}/{p}" for p in PERCENTS]


def test_figures(twinning):
    axes = twinning.plot()
    assert axes[0].figure.get_suptitle() == "RI$_R$ R dev, RI$_T$ T dev, 785 nm"
    fig = plot_baseline(twinning)
    assert len(fig.axes) == 2
    # Formulas 1 and 2 are applied to the spectra before the baseline removal
    highest = max(line.get_ydata().max() for line in fig.axes[0].lines if line.get_linestyle() == "--")
    assert highest == pytest.approx(2500, rel=0.03)
    fig = plot_harmonization(twinning.reference, twinning.twinned, twinning.correction_factor)
    assert len(fig.axes) == 4  # with the fingerprint range
    assert fig.axes[2].get_xlim() == (600, 1300)
    fig.canvas.draw()


def test_instrument_name():
    def name(**columns):
        return instrument(pd.DataFrame([dict(laser_wl=785, **columns)]))
    assert name(device_id="A B 785nm") == name(device_id="A B 785") == name(provider="A", device="B") == "A B"
    assert name(device_id="A B532") == "A B532"


def test_equation():
    assert equation(-436.2, 3119.1) == "y = 3119·LP − 436"
    assert equation(0.5, 1.234e6) == "y = 1.23·10$^{6}$·LP + 0.5"


@pytest.mark.parametrize("offset", [0.0, 0.7, 1.6])
def test_band_intensity_does_not_depend_on_the_position_of_the_points(offset):
    """The intensity of the next point is up to 8 % lower with 2 cm-1 per point."""
    x = np.arange(60 + offset, 400, 2.0)
    spe = Spectrum(x=x, y=1000 * np.exp(-0.5 * ((x - 144) / 5) ** 2) + np.random.default_rng(1).normal(0, 1, len(x)))
    cmp = component(frame("T", 0.5, 25), frame("R", 1, 50))
    intensity, position, _ = cmp.fit_reference_band(spe)
    assert position == pytest.approx(144, abs=0.1)
    assert intensity == pytest.approx(1000, rel=0.025)
