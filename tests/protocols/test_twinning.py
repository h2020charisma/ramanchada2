from typing import Any

import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
import pytest
import ramanchada2 as rc2
from ramanchada2.auxiliary.spectra.datasets2 import filtered_df, prepend_prefix
from ramanchada2.protocols.spectraframe import SpectraFrame
from ramanchada2.protocols.twinning import TwinningComponent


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
    axes: Any = cmp.plot()  # two panels, although annotated as Axes
    plt.savefig("test_twinning_evaluation.png")

    # CWA18134 6.5(a): the corrected-points overlay must be drawn
    assert any(
        "corrected" in str(line.get_label()).lower() for line in axes[0].get_lines()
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
