from typing import Any

import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
import pytest
import ramanchada2 as rc2
from ramanchada2.auxiliary.spectra.datasets2 import filtered_df, prepend_prefix
from ramanchada2.protocols.spectraframe import SpectraFrame
from ramanchada2.protocols.twinning import DEFAULT_GROUPING_COLS, TwinningComponent


def load_spectrum(row):
    return rc2.spectrum.Spectrum.from_local_file(row["filename"])


@pytest.fixture(scope="module")
def reference_with_replicates():
    df_ref = filtered_df(
        sample=["TiO2"], device=["BWtek"], provider=["FNMT-B"], laser_wl=["785"]
    )
    df_ref["filename"] = prepend_prefix(df_ref["filename"])
    df_ref["device_id"] = df_ref[["provider", "device", "laser_wl"]].agg(
        " ".join, axis=1
    )
    checkmetadata4twinning(df_ref, 25)
    df_ref["spectrum"] = df_ref.apply(load_spectrum, axis=1)
    return SpectraFrame.from_dataframe(df_ref, {"filename": "file_name"})


@pytest.fixture(scope="module")
def twinned_with_replicates():
    df_test = filtered_df(
        sample=["TiO2"], device=["BWtek"], provider=["ICV"], laser_wl=["785"]
    )
    df_test["filename"] = prepend_prefix(df_test["filename"])
    df_test["device_id"] = df_test[["provider", "device", "laser_wl"]].agg(
        " ".join, axis=1
    )
    checkmetadata4twinning(df_test, 25)
    df_test["spectrum"] = df_test.apply(load_spectrum, axis=1)
    return SpectraFrame.from_dataframe(df_test, {"filename": "file_name"})


def checkmetadata4twinning(df, expected_rows=25):
    for col in ["laser_power_mW", "laser_power_percent", "time_ms", "replicate"]:
        assert col in df.columns
        # these are strings in the test , we want numerics
        df[col] = df[col].astype(float)
    assert expected_rows == df.shape[0]


def plot_spectra(df: SpectraFrame, title="spectra", source="spectrum"):
    fig, ax = plt.subplots(1, 1, figsize=(12, 2))
    for index, row in df.iterrows():
        row[source].plot(ax=ax)
    plt.savefig("test_twinning_{}.png".format(title))


def test_twinning(
    reference_with_replicates: SpectraFrame, twinned_with_replicates: SpectraFrame
):

    grouping_cols = [
        col
        for col in reference_with_replicates.columns
        if col not in ["replicate", "file_name", "spectrum"]
    ]
    print(grouping_cols)
    cmp = TwinningComponent(
        twinned_with_replicates,
        reference_with_replicates,
        reference_band_nm=144.0,
        boundaries=(50, 3000),
        grouping_cols=grouping_cols,
    )

    cmp.derive_model()

    plot_spectra(cmp.reference, "reference", source="spectrum")
    plot_spectra(cmp.twinned, "twinned", source="spectrum")

    plot_spectra(cmp.reference, "reference_processed", source="spe_processed")
    plot_spectra(cmp.twinned, "twinned_processed", source="spe_processed")

    cmp.process(cmp.twinned, source="spe_processed", target="spectrum_harmonized")

    cmp.twinned.drop(
        columns=["spectrum", "spe_processed", "spectrum_harmonized"]
    ).to_csv("twinned.csv", index=False)
    cmp.reference.drop(columns=["spectrum", "spe_processed"]).to_csv(
        "reference.csv", index=False
    )

    plot_spectra(cmp.twinned, "spectrum_harmonized", source="spectrum_harmonized")

    print(cmp.twinned[["laser_power_mW", "area", "area_harmonized"]])
    axes: Any = cmp.plot()
    plt.savefig("test_twinning_evaluation.png")

    # CWA18134 6.5(a): the corrected-points overlay must be drawn
    assert any(
        "corrected" in str(line.get_label()).lower() for line in axes[1].get_lines()
    ), "missing CF-corrected overlay in the evaluation plot"

    # CWA18134 Formula 4: quality of harmonization per power pair + mean
    qhi = cmp.quality_factor()
    assert len(qhi) == len(cmp.reference) == len(cmp.twinned)
    assert qhi["qhi"].notna().all()
    assert (qhi["qhi"] <= 1.0).all()
    assert cmp.qhi_mean == pytest.approx(qhi["qhi"].mean())
    # the arithmetic of Formula 4 is verified by hand-computed values in
    # test_quality_factor_* below
    plt.close("all")


def make_component(area_reference, area_twinned):
    """TwinningComponent with synthetic frames, bypassing SpectraFrame averaging."""
    cmp = TwinningComponent.__new__(TwinningComponent)
    n_ref, n_twin = len(area_reference), len(area_twinned)
    cmp.reference = pd.DataFrame(
        {
            "laser_power_mW": np.arange(1.0, n_ref + 1),
            "area": np.asarray(area_reference, dtype=float),
        }
    )
    cmp.twinned = pd.DataFrame(
        {
            "laser_power_percent": np.arange(10.0, 10.0 * (n_twin + 1), 10.0),
            "laser_power_mW": 2.0 * np.arange(1.0, n_twin + 1),
            "area_harmonized": np.asarray(area_twinned, dtype=float),
        }
    )
    return cmp


def test_quality_factor_hand_computed():
    # Q_HI = 1 - |A_R - A_T| / A_R
    # A_R=100, A_T=90  -> 1 - 10/100 = 0.9
    # A_R=100, A_T=110 -> 1 - 10/100 = 0.9 (symmetric around A_R)
    # A_R=100, A_T=100 -> 1.0
    cmp = make_component([100.0, 100.0, 100.0], [90.0, 110.0, 100.0])
    qhi = cmp.quality_factor()
    assert qhi["qhi"].to_numpy() == pytest.approx([0.9, 0.9, 1.0])
    assert qhi["area_reference"].tolist() == [100.0, 100.0, 100.0]
    assert qhi["area_twinned_harmonized"].tolist() == [90.0, 110.0, 100.0]
    assert qhi["laser_power_percent"].tolist() == [10.0, 20.0, 30.0]
    assert cmp.qhi_mean == pytest.approx((0.9 + 0.9 + 1.0) / 3)


def test_quality_factor_mean_over_pairs():
    # pairs: (200, 150) -> 0.75 ; (50, 60) -> 0.8 ; (10, 0) -> 0.0 ; (40, 40) -> 1.0
    cmp = make_component([200.0, 50.0, 10.0, 40.0], [150.0, 60.0, 0.0, 40.0])
    qhi = cmp.quality_factor()
    assert qhi["qhi"].to_numpy() == pytest.approx([0.75, 0.8, 0.0, 1.0])
    assert cmp.qhi_mean == pytest.approx((0.75 + 0.8 + 0.0 + 1.0) / 4)
    assert cmp.qhi_mean == pytest.approx(0.6375)


def test_quality_factor_custom_columns_and_target():
    cmp = make_component([100.0], [90.0])
    cmp.reference["a_ref"] = [100.0]
    cmp.twinned["a_tw"] = [80.0]
    qhi = cmp.quality_factor(source_reference="a_ref", source_twinned="a_tw", target="q")
    assert qhi["q"].to_numpy() == pytest.approx([0.8])
    assert cmp.qhi_mean == pytest.approx(0.8)


def test_quality_factor_row_count_mismatch():
    cmp = make_component([100.0, 100.0, 100.0], [90.0, 110.0])
    with pytest.raises(ValueError, match="3 and 2 rows"):
        cmp.quality_factor()


def test_quality_factor_missing_columns():
    cmp = make_component([100.0], [90.0])
    with pytest.raises(ValueError, match="missing_column"):
        cmp.quality_factor(source_twinned="missing_column")
    with pytest.raises(ValueError, match="missing_column"):
        cmp.quality_factor(source_reference="missing_column")
    # quality_factor requires process() to have filled area_harmonized
    cmp.twinned = cmp.twinned.drop(columns=["area_harmonized"])
    with pytest.raises(ValueError, match="process"):
        cmp.quality_factor()
    cmp = make_component([100.0], [90.0])
    cmp.twinned = cmp.twinned.drop(columns=["laser_power_percent"])
    with pytest.raises(ValueError, match="laser_power_percent"):
        cmp.quality_factor()


@pytest.mark.parametrize("bad", [0.0, -5.0, np.nan, np.inf])
def test_quality_factor_invalid_reference_area(bad):
    cmp = make_component([100.0, bad, 100.0, bad], [90.0, 90.0, 90.0, 90.0])
    with pytest.raises(ValueError, match=r"offending rows \[1, 3\]"):
        cmp.quality_factor()


@pytest.mark.parametrize("bad", [-1.0, np.nan, np.inf, -np.inf])
def test_quality_factor_invalid_twinned_area(bad):
    # NaN must not silently drop out of the mean
    cmp = make_component([100.0, 100.0, 100.0], [90.0, bad, 100.0])
    with pytest.raises(ValueError, match=r"offending rows \[1\]"):
        cmp.quality_factor()


def test_quality_factor_zero_twinned_area_is_valid():
    # a zero harmonized area is finite and >= 0: Q_HI = 1 - 100/100 = 0
    cmp = make_component([100.0], [0.0])
    qhi = cmp.quality_factor()
    assert qhi["qhi"].to_numpy() == pytest.approx([0.0])


def test_quality_factor_empty_frames():
    cmp = make_component([], [])
    with pytest.raises(ValueError, match="empty"):
        cmp.quality_factor()


def test_quality_factor_min_pairs():
    cmp = make_component([100.0] * 4, [90.0] * 4)
    with pytest.raises(ValueError, match="at least 5"):
        cmp.quality_factor(min_pairs=5)
    # no default rule: a single pair is accepted when min_pairs is None
    assert make_component([100.0], [90.0]).quality_factor()["qhi"].iloc[0] == pytest.approx(0.9)
    # exactly min_pairs is accepted
    qhi = make_component([100.0] * 5, [90.0] * 5).quality_factor(min_pairs=5)
    assert len(qhi) == 5


# ---------------------------------------------------------------------------
# power_column, peak_prominence_coeff, reference band check, qhi verdict,
# validation_qhi and plot (synthetic spectra)
# ---------------------------------------------------------------------------

PERCENT_GROUPING = ["sample", "provider", "device", "device_id", "laser_wl", "laser_power_percent", "time_ms"]
POWERS = [10.0, 20.0, 30.0, 40.0, 50.0]
# prominence = 10 x MAD noise: only the synthetic band is a candidate (the default 0.01 fits every noise bump, slow)
NOISE_ROBUST_PROMINENCE = 10.0


def synthetic_frame(
    provider,
    percents,
    slope,
    seed,
    mw_factor=None,
    mw_column=True,
    x_min=50.0,
    nan_below=None,
    time_ms=1000.0,
    replicates=2,
):
    """SpectraFrame of Gaussian bands at 144 nm with height slope * percent + noise.

    mw_factor: laser_power_mW = mw_factor * percent; None gives an all-NaN mW column
    (or no mW column at all if mw_column is False).
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(x_min, 400.0, 351)
    rows = []
    for percent in percents:
        for replicate in range(replicates):
            y = (
                slope * percent * np.exp(-0.5 * ((x - 144.0) / 4.0) ** 2)
                + 5.0
                + rng.normal(0.0, 0.05, x.size)
            )
            if nan_below is not None:
                y[x < nan_below] = np.nan
            row = {
                "sample": "TiO2",
                "provider": provider,
                "device": "dev",
                "device_id": provider + " dev 785",
                "laser_wl": 785,
                "laser_power_percent": float(percent),
                "time_ms": time_ms,
                "replicate": replicate,
                "spectrum": rc2.spectrum.Spectrum(x=x, y=y),
            }
            if mw_column:
                row["laser_power_mW"] = np.nan if mw_factor is None else mw_factor * percent
            rows.append(row)
    return SpectraFrame.from_dataframe(pd.DataFrame(rows), {})


def percent_frames(slope_twinned=5.0, twinned_percents=(30.0, 10.0, 50.0, 20.0, 40.0), seed=0, mw_column=False):
    reference = synthetic_frame("REF", POWERS, 10.0, seed, mw_column=mw_column)
    twinned = synthetic_frame("TW", twinned_percents, slope_twinned, seed + 1, mw_column=mw_column)
    return twinned, reference


@pytest.fixture(scope="module")
def percent_component():
    """Derived percent-mode component; shuffled twinned rows, no mW column. Tests must not change it."""
    twinned, reference = percent_frames()
    cmp = TwinningComponent(
        twinned,
        reference,
        boundaries=(50, 400),
        peak_prominence_coeff=NOISE_ROBUST_PROMINENCE,
        grouping_cols=PERCENT_GROUPING,
        power_column="laser_power_percent",
    )
    cmp.derive_model()
    cmp.process(cmp.twinned, source="spe_processed", target="spectrum_harmonized")
    cmp.quality_factor(qhi_min=0.9)
    return cmp


def test_power_column_invalid():
    twinned, reference = percent_frames()
    for bad in ["laser_power", "mW", None, ""]:
        with pytest.raises(ValueError, match="power_column"):
            TwinningComponent(twinned, reference, grouping_cols=PERCENT_GROUPING, power_column=bad)


def test_power_column_default_is_mW():
    assert TwinningComponent.power_column == "laser_power_mW"
    assert TwinningComponent.peak_prominence_coeff == 0.01
    assert TwinningComponent.__new__(TwinningComponent).power_column == "laser_power_mW"


def test_percent_mode_pairs_shuffled_rows_without_mW_column(percent_component):
    cmp = percent_component
    assert cmp.power_column == "laser_power_percent"
    assert "laser_power_mW" not in cmp.grouping_cols
    for frame in (cmp.reference, cmp.twinned):
        assert "laser_power_mW" not in frame.columns
        assert frame["laser_power_percent"].tolist() == POWERS
        assert list(frame.index) == list(range(len(POWERS)))
    # same percent, same time: the power ratio is 1 for every pair
    assert cmp.twinned["laser_power_ratio"].to_numpy(dtype=float) == pytest.approx(1.0)
    # reference slope 10 per %, twinned slope 5 per %: CF = 2
    assert cmp.correction_factor == pytest.approx(2.0, rel=0.15)
    assert cmp.linreg_reference[1] == pytest.approx(10.0, rel=0.15)
    assert cmp.linreg_twinned[1] == pytest.approx(5.0, rel=0.15)
    qhi = cmp.quality_factor()
    assert not [c for c in qhi.columns if c.endswith("mW") or "_mW_" in c]
    assert qhi["laser_power_percent"].tolist() == POWERS
    assert (qhi["qhi"] > 0.9).all()
    assert cmp.qhi_mean > 0.9


def test_percent_mode_all_nan_mW_column_and_grouping_cols_not_mutated():
    twinned, reference = percent_frames(mw_column=True)  # laser_power_mW is all-NaN
    assert reference["laser_power_mW"].isna().all()
    cols = PERCENT_GROUPING + ["laser_power_mW"]
    cols_before = list(cols)
    cmp = TwinningComponent(twinned, reference, grouping_cols=cols, power_column="laser_power_percent")
    assert cols == cols_before  # the caller's list is not modified
    assert cmp.grouping_cols is not cols
    assert "laser_power_mW" not in cmp.grouping_cols
    assert len(cmp.reference) == len(cmp.twinned) == len(POWERS)
    # default grouping columns: the module level default is not modified either
    default_before = list(DEFAULT_GROUPING_COLS)
    cmp = TwinningComponent(twinned, reference, power_column="laser_power_percent")
    assert list(DEFAULT_GROUPING_COLS) == default_before
    assert "laser_power_mW" in default_before
    assert "laser_power_mW" not in cmp.grouping_cols
    assert len(cmp.twinned) == len(POWERS)


def test_percent_mode_requires_percent_in_grouping_cols():
    twinned, reference = percent_frames()
    cols = [c for c in PERCENT_GROUPING if c != "laser_power_percent"]
    with pytest.raises(ValueError, match="laser_power_percent"):
        TwinningComponent(twinned, reference, grouping_cols=cols, power_column="laser_power_percent")


def test_percent_mode_mismatching_power_sets():
    twinned, reference = percent_frames(twinned_percents=(10.0, 20.0, 30.0, 40.0, 60.0))
    with pytest.raises(ValueError, match="differ"):
        TwinningComponent(twinned, reference, grouping_cols=PERCENT_GROUPING, power_column="laser_power_percent")
    # different number of powers
    twinned, reference = percent_frames(twinned_percents=(10.0, 20.0, 30.0, 40.0))
    with pytest.raises(ValueError, match="differ"):
        TwinningComponent(twinned, reference, grouping_cols=PERCENT_GROUPING, power_column="laser_power_percent")


def test_percent_mode_duplicate_power_values():
    # same percent measured at two integration times: pairing by percent would be ambiguous
    twinned, reference = percent_frames()
    extra = synthetic_frame("TW", [10.0], 5.0, 7, mw_column=False, time_ms=2000.0)
    twinned = SpectraFrame(pd.concat([twinned, extra], ignore_index=True))
    with pytest.raises(ValueError, match="Duplicate"):
        TwinningComponent(twinned, reference, grouping_cols=PERCENT_GROUPING, power_column="laser_power_percent")


def test_reference_band_outside_window_reference():
    twinned, reference = percent_frames()
    cmp = TwinningComponent(
        twinned,
        reference,
        boundaries=(200, 400),  # trims the 144 nm band away
        grouping_cols=PERCENT_GROUPING,
        power_column="laser_power_percent",
    )
    with pytest.raises(ValueError, match=r"reference_band_nm=144.0 .*reference frame, row 0"):
        cmp.derive_model()


def test_reference_band_outside_window_twinned():
    reference = synthetic_frame("REF", POWERS, 10.0, 0, mw_column=False)
    twinned = synthetic_frame("TW", POWERS, 5.0, 1, mw_column=False, x_min=160.0)
    cmp = TwinningComponent(
        twinned,
        reference,
        boundaries=(50, 400),
        grouping_cols=PERCENT_GROUPING,
        power_column="laser_power_percent",
    )
    with pytest.raises(ValueError, match=r"twinned frame, row 0"):
        cmp.derive_model()


def test_reference_band_in_non_finite_region_of_twinned():
    # the x range covers 144 nm but y is NaN there: not usable
    reference = synthetic_frame("REF", POWERS, 10.0, 0, mw_column=False)
    twinned = synthetic_frame("TW", POWERS, 5.0, 1, mw_column=False, nan_below=150.0)
    cmp = TwinningComponent(
        twinned,
        reference,
        boundaries=(50, 400),
        grouping_cols=PERCENT_GROUPING,
        power_column="laser_power_percent",
    )
    with pytest.raises(ValueError, match=r"twinned frame, row 0"):
        cmp.derive_model()


class StubSpectrum:
    """Records the prominence passed to find_peak_multipeak, then fails (calc_peak_intensity swallows that)."""

    def __init__(self):
        self.prominence = None

    def trim_axes(self, **kwargs):
        return self

    def y_noise_MAD(self):
        return 2.0

    def find_peak_multipeak(self, prominence):
        self.prominence = prominence
        raise RuntimeError("stop here")


def test_peak_prominence_coeff_default_and_override(capsys):
    twinned, reference = percent_frames()
    cmp = TwinningComponent(twinned, reference, grouping_cols=PERCENT_GROUPING, power_column="laser_power_percent")
    assert cmp.peak_prominence_coeff == 0.01
    spe = StubSpectrum()
    assert cmp.calc_peak_intensity(spe) == (None, None, None)  # type: ignore[arg-type]
    assert spe.prominence == pytest.approx(0.02)  # MAD 2.0 * 0.01

    cmp = TwinningComponent(
        twinned,
        reference,
        grouping_cols=PERCENT_GROUPING,
        power_column="laser_power_percent",
        peak_prominence_coeff=0.5,
    )
    spe = StubSpectrum()
    cmp.calc_peak_intensity(spe)  # type: ignore[arg-type]
    assert spe.prominence == pytest.approx(1.0)
    # an explicit argument still wins
    spe = StubSpectrum()
    cmp.calc_peak_intensity(spe, prominence_coeff=0.25)  # type: ignore[arg-type]
    assert spe.prominence == pytest.approx(0.5)
    capsys.readouterr()


@pytest.mark.parametrize("bad", [0.0, -0.1, np.nan, np.inf, "x", None])
def test_peak_prominence_coeff_invalid(bad):
    twinned, reference = percent_frames()
    with pytest.raises(ValueError, match="peak_prominence_coeff"):
        TwinningComponent(
            twinned,
            reference,
            grouping_cols=PERCENT_GROUPING,
            power_column="laser_power_percent",
            peak_prominence_coeff=bad,
        )


def test_quality_factor_verdict():
    # Q_HI: 0.9, 0.9, 1.0 -> mean 0.9333
    cmp = make_component([100.0, 100.0, 100.0], [90.0, 110.0, 100.0])
    cmp.quality_factor()
    assert cmp.qhi_passed is None
    cmp.quality_factor(qhi_min=0.9)
    assert cmp.qhi_passed is True
    cmp.quality_factor(qhi_min=0.95)
    assert cmp.qhi_passed is False
    assert isinstance(cmp.qhi_passed, bool)
    # the verdict is >=: the mean equal to the threshold passes
    cmp = make_component([100.0, 100.0], [75.0, 100.0])  # 0.75, 1.0 -> 0.875
    cmp.quality_factor(qhi_min=0.875)
    assert cmp.qhi_passed is True
    # a later call without a threshold resets the verdict
    cmp.quality_factor()
    assert cmp.qhi_passed is None


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, "high"])
def test_quality_factor_rejects_non_finite_qhi_min(bad):
    cmp = make_component([100.0], [90.0])
    with pytest.raises(ValueError, match="qhi_min"):
        cmp.quality_factor(qhi_min=bad)


def test_validation_qhi_requires_derived_model():
    twinned, reference = percent_frames()
    cmp = TwinningComponent(
        twinned,
        reference,
        boundaries=(50, 400),
        grouping_cols=PERCENT_GROUPING,
        power_column="laser_power_percent",
    )
    with pytest.raises(ValueError, match="derive_model"):
        cmp.validation_qhi(twinned, reference)


def snapshot_state(cmp):
    return {
        "reference": cmp.reference,
        "twinned": cmp.twinned,
        "reference_data": cmp.reference.drop(columns=["spectrum", "spe_processed"]).copy(),
        "twinned_data": cmp.twinned.drop(columns=["spectrum", "spe_processed", "spectrum_harmonized"]).copy(),
        "correction_factor": cmp.correction_factor,
        "qhi_mean": cmp.qhi_mean,
        "qhi_passed": cmp.qhi_passed,
        "linreg_reference": cmp.linreg_reference,
        "linreg_twinned": cmp.linreg_twinned,
    }


def assert_same_state(before, cmp):
    assert cmp.reference is before["reference"]
    assert cmp.twinned is before["twinned"]
    pd.testing.assert_frame_equal(
        cmp.reference.drop(columns=["spectrum", "spe_processed"]), before["reference_data"]
    )
    pd.testing.assert_frame_equal(
        cmp.twinned.drop(columns=["spectrum", "spe_processed", "spectrum_harmonized"]), before["twinned_data"]
    )
    assert cmp.correction_factor == before["correction_factor"]
    assert cmp.qhi_mean == before["qhi_mean"]
    assert cmp.qhi_passed == before["qhi_passed"]
    assert cmp.linreg_reference == before["linreg_reference"]
    assert cmp.linreg_twinned == before["linreg_twinned"]


def test_validation_qhi_leaves_state_unchanged(percent_component):
    cmp = percent_component
    assert cmp.validation_qhi_mean is None and cmp.validation_qhi_passed is None
    before = snapshot_state(cmp)
    # new spectra (other noise, other row order) of the same instruments, not used to derive the CF
    twinned = synthetic_frame("TW", (20.0, 50.0, 10.0, 40.0, 30.0), 5.0, 101, mw_column=False)
    reference = synthetic_frame("REF", (40.0, 10.0, 30.0, 50.0, 20.0), 10.0, 100, mw_column=False)
    result = cmp.validation_qhi(twinned, reference, min_pairs=5, qhi_min=0.9)
    assert len(result) == 5
    assert result["laser_power_percent"].tolist() == POWERS
    assert (result["qhi"] > 0.9).all()
    assert cmp.validation_qhi_mean == pytest.approx(result["qhi"].mean())
    assert cmp.validation_qhi_mean > 0.9
    assert cmp.validation_qhi_passed is True
    assert_same_state(before, cmp)
    # the same CF is applied to the validation twinned spectra (not re-derived)
    assert cmp.correction_factor == before["correction_factor"]
    # the validation of a miscalibrated twinned instrument fails the verdict
    twinned_bad = synthetic_frame("TW", POWERS, 2.5, 102, mw_column=False)
    result = cmp.validation_qhi(twinned_bad, reference, qhi_min=0.9)
    assert cmp.validation_qhi_mean < 0.9
    assert cmp.validation_qhi_passed is False
    assert (result["qhi"] < 0.9).all()
    # without a threshold there is no verdict
    cmp.validation_qhi(twinned, reference)
    assert cmp.validation_qhi_passed is None
    assert_same_state(before, cmp)


def test_validation_qhi_same_data_matches_quality_factor():
    # validating the very spectra that derived the CF repeats the preprocessing exactly
    twinned, reference = percent_frames()
    cmp = TwinningComponent(
        twinned,
        reference,
        boundaries=(50, 400),
        peak_prominence_coeff=NOISE_ROBUST_PROMINENCE,
        grouping_cols=PERCENT_GROUPING,
        power_column="laser_power_percent",
    )
    cmp.derive_model()
    cmp.process(cmp.twinned, source="spe_processed", target="spectrum_harmonized")
    expected = cmp.quality_factor()
    result = cmp.validation_qhi(twinned, reference)
    assert result["qhi"].to_numpy() == pytest.approx(expected["qhi"].to_numpy())
    assert cmp.validation_qhi_mean == pytest.approx(cmp.qhi_mean)


def test_validation_qhi_pairing_and_band_errors(percent_component):
    twinned, reference = percent_frames(twinned_percents=(10.0, 20.0, 30.0, 40.0, 60.0))
    with pytest.raises(ValueError, match="differ"):
        percent_component.validation_qhi(twinned, reference)
    reference = synthetic_frame("REF", POWERS, 10.0, 0, mw_column=False, x_min=160.0)
    twinned = synthetic_frame("TW", POWERS, 5.0, 1, mw_column=False)
    with pytest.raises(ValueError, match=r"reference frame, row 0"):
        percent_component.validation_qhi(twinned, reference)


def plot_ready_component(power_column):
    cmp = TwinningComponent.__new__(TwinningComponent)
    cmp.power_column = power_column
    n = 3
    normalized = {
        power_column + "_normalized": [1.0, 2.0, 3.0] if power_column == "laser_power_mW" else [10.0, 20.0, 30.0]
    }
    cmp.reference_band_nm = 144.0
    cmp.reference = pd.DataFrame(
        {
            "device_id": ["ref 785nm"] * n,
            "laser_wl": [785] * n,
            **normalized,
            "laser_power_mW": [1.0, 2.0, 3.0],
            "laser_power_percent": [10.0, 20.0, 30.0],
            "peak_intensity": [10.0, 20.0, 30.0],
            "area": [100.0, 200.0, 300.0],
        }
    )
    cmp.twinned = pd.DataFrame(
        {
            "device_id": ["tw 785nm"] * n,
            "laser_wl": [785] * n,
            **normalized,
            "laser_power_mW": [2.0, 4.0, 6.0],
            "laser_power_percent": [10.0, 20.0, 30.0],
            "peak_intensity": [5.0, 10.0, 15.0],
            "area": [50.0, 100.0, 150.0],
            "area_harmonized": [100.0, 200.0, 300.0],
        }
    )
    cmp.linreg_reference = (0.0, 10.0)
    cmp.linreg_twinned = (0.0, 5.0)
    cmp.correction_factor = 2.0
    return cmp


@pytest.mark.parametrize(
    "power_column, xlabel",
    [("laser_power_mW", "Laser power of RI$_R$ / mW"), ("laser_power_percent", "Laser power of RI$_R$ / %")],
)
def test_plot_does_not_touch_current_axes(power_column, xlabel):
    plt.close("all")
    cmp = plot_ready_component(power_column)
    fig_other, ax_other = plt.subplots()
    ax_other.set_xticks([1.0, 2.0, 3.0])
    ax_other.set_xticklabels(["a", "b", "c"])
    fig_plot, axes = plt.subplots(1, 2)
    plt.figure(fig_other.number)  # the current figure/axes is not the one that is plotted into
    assert plt.gca() is ax_other

    result = cmp.plot(ax=axes)

    assert isinstance(result, np.ndarray)
    assert result is axes
    assert plt.gcf() is fig_other
    assert plt.gca() is ax_other
    assert [t.get_text() for t in ax_other.get_xticklabels()] == ["a", "b", "c"]
    assert list(ax_other.get_xticks()) == [1.0, 2.0, 3.0]
    # the x label matches the plotted quantity: both instruments over the power of the reference
    assert axes[0].get_xlabel() == xlabel
    plotted_x = [line.get_xdata() for line in axes[0].get_lines()]
    expected_x = cmp.reference[power_column].tolist()
    assert [list(x) for x in plotted_x if len(x) == 3] == [expected_x] * 2
    plt.close("all")


def test_plot_creates_three_panels():
    plt.close("all")
    axes = plot_ready_component("laser_power_mW").plot()
    assert isinstance(axes, np.ndarray) and len(axes) == 3
    assert axes[0].figure.get_suptitle() == "RI$_R$ ref, RI$_T$ tw, 785 nm"
    corrected = [line for line in axes[1].get_lines() if "corrected" in str(line.get_label())]
    assert list(corrected[0].get_ydata()) == [10.0, 20.0, 30.0]
    assert "mean 1.00" in axes[2].get_title(loc="left")
    plt.close("all")
