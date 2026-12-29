"""CHARISMA twinning protocol (CWA18134).

TwinningComponent derives the correction factor (CF) between a reference and
a twinned instrument, harmonizes the twinned spectra and, with
quality_factor(), evaluates the quality of harmonization Q_HI (Formula 4):
Q_HI = 1 - |A_R - A_T| / A_R per laser power pair, averaged over the pairs
(1 is ideal, above 0.9 very good). quality_factor() rejects non-finite or
non-positive reference areas, non-finite or negative twinned areas and empty
frames with a ValueError, and takes an optional min_pairs (CWA18134 6.2 asks
for 5 laser powers; no default rule is applied) and an optional qhi_min
threshold that yields a pass/fail verdict (qhi_passed).

Laser power: by default the power is taken from the laser_power_mW column and
reference/twinned rows are paired positionally. When the power in mW is not
known, power_column="laser_power_percent" averages without the mW column,
pairs reference and twinned rows by their (numerically sorted) percent values
and uses the percent for the power ratio, the regression, Q_HI and the plot.

The reference band (reference_band_nm, default 144 nm for TiO2) must lie inside
the usable window of every processed spectrum (checked in derive_model()).

validation_qhi() evaluates Q_HI for spectra that were NOT used to derive the
CF (CWA18134 validation), applying the already derived CF without re-deriving.
"""
import copy
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from ramanchada2.misc.plottable import Plottable
from ramanchada2.protocols.spectraframe import SpectraFrame
from ramanchada2.spectrum import Spectrum

POWER_COLUMNS = ("laser_power_mW", "laser_power_percent")

DEFAULT_GROUPING_COLS = (
    "sample",
    "provider",
    "device",
    "laser_wl",
    "laser_power_percent",
    "laser_power_mW",
    "time_ms",
)


class TwinningComponent(Plottable):
    """
    TwinningComponent is an implementation of CHARISMA Twinning protocol CWA18134 Sep 2024
    https://www.cencenelec.eu/media/CEN-CENELEC/CWAs/RI/2024/cwa18134-1.pdf
    It expects reference spectra and test spectra (to be twinned) as SpectraFrame objects.

    Attributes:
        grouping_cols (list): The SpectraFrame may contain replicates, which will be averaged by grouping by
            columns except replicates, e.g.
            ['sample', 'provider', 'laser_wl', 'laser_power_percent', 'laser_power_mW', 'time_ms'].
            This is the list actually used for averaging: a copy of the argument (the caller's list is never
            modified), without 'laser_power_mW' if power_column is 'laser_power_percent'.

        reference (SpectraFrame): The averaged reference spectra.

        twinned (SpectraFrame): The averaged spectra to be twinned.

        boundaries (tuple): A tuple representing the boundaries for analysis (default: (50, 2000)).

        power_column (str): The laser power column used for the power ratio, the regression, Q_HI and the plot,
            'laser_power_mW' (default) or 'laser_power_percent' (when the power in mW is unknown).

        peak_prominence_coeff (float): Coefficient of the noise (MAD) giving the peak prominence used by
            calc_peak_intensity() when no prominence_coeff is passed (default 0.01).

        linreg_reference (tuple): Placeholder for storing the result of a linear regression on the reference spectra.
            Defaults to a tuple (None, None) which can later hold the regression slope and intercept.

        linreg_twinned (tuple): Placeholder for storing the result of a linear regression on the twinned spectra.
            Defaults to a tuple (None, None) which can later hold the regression slope and intercept.

        correction_factor (float): A scaling factor derived as ratio of slopes as defined in CWA18134.

        qhi_mean (float): Average quality of harmonization (Q_HI, CWA18134 Formula 4) over the
            laser power pairs, filled by quality_factor(); 1 is ideal, values above 0.9 very good.

        qhi_passed (bool): Verdict qhi_mean >= qhi_min of the last quality_factor() call; None if no qhi_min
            was given.

        validation_qhi_mean (float): Average Q_HI of the last validation_qhi() call (spectra not used to derive
            the CF); None before the first call.

        validation_qhi_passed (bool): Verdict of the last validation_qhi() call; None if no qhi_min was given.

        reference_band_nm (float): The position of the band (in nm) of interest for analysis, with a default
            value of 144 (TiO2). It must lie inside the usable window of every processed spectrum.

    Methods:
        __init__(self, twinned, reference, boundaries=None, reference_band_nm=144.0, grouping_cols=None,
                 power_column="laser_power_mW", peak_prominence_coeff=0.01):
            Initializes a new TwinningComponent object by averaging the provided twinned and reference spectra
            based on the grouping columns. Optionally, boundaries for analysis, a band position, the laser power
            column and the peak prominence coefficient can be specified.

    Parameters:
        twinned (SpectraFrame): The SpectraFrame representing the twinned data.
        reference (SpectraFrame): The SpectraFrame representing the reference data.
        boundaries (tuple, optional): Optional boundary values to restrict the analysis region (default: (50, 2000)).
        reference_band_nm (float, optional): The band position to focus the analysis on (default: 144 for TiO2).
        grouping_cols (list, optional): Columns to group the replicates by (default: DEFAULT_GROUPING_COLS).
        power_column (str, optional): 'laser_power_mW' (default, rows are paired positionally) or
            'laser_power_percent' (rows are paired by the percent value; the mW column may be absent or empty).
            Any other value raises ValueError. In percent mode ValueError is also raised if a frame has duplicate
            percent values or if the two frames have different sets of percent values.
        peak_prominence_coeff (float, optional): Peak prominence as a multiple of the MAD noise (default 0.01).
    """

    # class level defaults, also valid for instances created without __init__
    power_column: str = "laser_power_mW"
    peak_prominence_coeff: float = 0.01
    qhi_mean: Optional[float] = None
    qhi_passed: Optional[bool] = None
    validation_qhi_mean: Optional[float] = None
    validation_qhi_passed: Optional[bool] = None
    _model_derived: bool = False

    def __init__(
        self,
        twinned: SpectraFrame,
        reference: SpectraFrame,
        boundaries=None,
        reference_band_nm=144.0,
        grouping_cols=None,
        power_column="laser_power_mW",
        peak_prominence_coeff=0.01,
    ):
        if power_column not in POWER_COLUMNS:
            raise ValueError(
                "power_column must be one of {}, got {!r}".format(
                    list(POWER_COLUMNS), power_column
                )
            )
        try:
            coeff = float(peak_prominence_coeff)
        except (TypeError, ValueError):
            coeff = float("nan")
        if not (np.isfinite(coeff) and coeff > 0):
            raise ValueError(
                "peak_prominence_coeff must be finite and > 0, got {!r}".format(
                    peak_prominence_coeff
                )
            )
        self.power_column = power_column
        self.peak_prominence_coeff = coeff
        # a copy: neither the caller's list nor the default is modified
        cols = list(DEFAULT_GROUPING_COLS if grouping_cols is None else grouping_cols)
        if power_column == "laser_power_percent":
            # the mW column may be absent or all-NaN, and groupby drops NaN keys
            cols = [c for c in cols if c != "laser_power_mW"]
            if "laser_power_percent" not in cols:
                raise ValueError(
                    "grouping_cols must contain 'laser_power_percent' when "
                    "power_column is 'laser_power_percent'"
                )
        self.grouping_cols = cols
        self.twinned, self.reference = self._average_and_pair(twinned, reference)
        self.boundaries = (50, 2000) if boundaries is None else boundaries
        self.linreg_reference = (None, None)
        self.linreg_twinned = (None, None)
        self.correction_factor: float = 1.0
        self.qhi_mean = None
        self.qhi_passed = None
        self.validation_qhi_mean = None
        self.validation_qhi_passed = None
        self.reference_band_nm = reference_band_nm

    def _average_and_pair(self, twinned: SpectraFrame, reference: SpectraFrame):
        """Average the replicates; in percent mode also pair the rows by laser_power_percent.

        Returns (twinned, reference) as new SpectraFrame objects.
        """
        twinned_avg = twinned.average(grouping_cols=self.grouping_cols)
        reference_avg = reference.average(grouping_cols=self.grouping_cols)
        if self.power_column == "laser_power_percent":
            twinned_avg, reference_avg = self._pair_by_percent(
                twinned_avg, reference_avg
            )
        return twinned_avg, reference_avg

    @staticmethod
    def _pair_by_percent(twinned: SpectraFrame, reference: SpectraFrame):
        column = "laser_power_percent"
        sorted_frames = {}
        values = {}
        for name, frame in (("reference", reference), ("twinned", twinned)):
            if column not in frame.columns:
                raise ValueError(
                    "Column '{}' not found in the {} frame".format(column, name)
                )
            numeric = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
            if not np.isfinite(numeric).all():
                raise ValueError(
                    "Column '{}' of the {} frame has non-numeric or non-finite values".format(
                        column, name
                    )
                )
            order = np.argsort(numeric, kind="stable")
            sorted_frame = SpectraFrame(frame.iloc[order].reset_index(drop=True))
            sorted_frame[column] = numeric[order]
            sorted_frames[name] = sorted_frame
            values[name] = numeric[order]
            if len(numeric) > 1 and np.isclose(values[name][1:], values[name][:-1]).any():
                raise ValueError(
                    "Duplicate {} values in the {} frame, pairing is ambiguous: {}".format(
                        column, name, values[name].tolist()
                    )
                )
        if len(values["reference"]) != len(values["twinned"]) or not np.isclose(
            values["reference"], values["twinned"]
        ).all():
            raise ValueError(
                "The {} values of the reference {} and the twinned {} frames differ".format(
                    column, values["reference"].tolist(), values["twinned"].tolist()
                )
            )
        return sorted_frames["twinned"], sorted_frames["reference"]

    def normalize_by_laserpower_time(self, source="spectrum", target="spectrum"):
        power = self.power_column
        for (index_refere4nce, row_reference), (index_twinned, row_twinned) in zip(
            self.reference.iterrows(), self.twinned.iterrows()
        ):
            laser_power_ratio = row_reference[power] / row_twinned[power]
            time_ratio = row_reference["time_ms"] / row_twinned["time_ms"]
            spe = row_twinned[source]
            self.twinned.at[index_twinned, target] = (
                spe * laser_power_ratio * time_ratio
            )
            self.twinned.at[index_twinned, "laser_power_ratio"] = laser_power_ratio
            self.twinned.at[index_twinned, "time_ratio"] = time_ratio

    def calc_peak_intensity(
        self,
        spe: Spectrum,
        boundaries=None,
        prominence_coeff=None,
        no_fit=False,
        peak_intensity="height",
    ):
        try:
            if prominence_coeff is None:
                prominence_coeff = self.peak_prominence_coeff
            if boundaries is None:
                boundaries = (self.reference_band_nm - 50, self.reference_band_nm + 50)
            # TODO: Check if the MyPy type ignores below can be handled better.
            spe = spe.trim_axes(method="x-axis", boundaries=boundaries)  # type: ignore
            prominence = spe.y_noise_MAD() * prominence_coeff
            candidates = spe.find_peak_multipeak(prominence=prominence)  # type: ignore
            fit_res = spe.fit_peak_multimodel(  # type: ignore
                profile="Voigt", candidates=candidates, no_fit=no_fit
            )
            df = fit_res.to_dataframe_peaks()
            df["sorted"] = abs(
                df["center"] - self.reference_band_nm
            )  # closest peak to 144
            df_sorted = df.sort_values(by="sorted")

            # we get actual y value, not height or amplitude
            index_left = np.searchsorted(
                spe.x, df_sorted["center"].iloc[0], side="left", sorter=None
            )
            index_right = np.searchsorted(
                spe.x, df_sorted["center"].iloc[0], side="right", sorter=None
            )
            if index_right == index_left:
                peak_intensity = spe.y[index_left]
                peak_position = spe.x[index_left]
            else:
                peak_intensity = (spe.y[index_right] + spe.y[index_left]) / 2.0
                peak_position = (spe.x[index_right] + spe.x[index_left]) / 2

            # _label = "intensity = {:.3f} {} ={:.3f} amplitude={:.3f} center={:.1f}".format(
            #    intensity_val,peak_intensity,df_sorted.iloc[0][peak_intensity],
            #    df_sorted.iloc[0]["amplitude"],df_sorted.iloc[0]["center"])

            return peak_intensity, peak_position, fit_res
        except Exception as err:
            print(err)
            return None, None, None

    def laser_power_regression(
        self, df: SpectraFrame, boundaries=None, no_fit=False, source="spectrum"
    ):
        # fig, ax = plt.subplots(df.shape[0],1,figsize=(12,12))
        r = 0
        for index, row in df.iterrows():
            spe = row[source]
            if boundaries is None:
                boundaries = (self.reference_band_nm - 50, self.reference_band_nm + 50)
            peak_intensity, peak_position, fit_res = self.calc_peak_intensity(
                spe, boundaries=boundaries, no_fit=no_fit
            )
            df.at[index, "peak_intensity"] = peak_intensity
            df.at[index, "peak_position"] = peak_position
            # spe.trim_axes(method='x-axis',boundaries=boundaries).plot(ax=ax[r], fmt=':',label=row["laser_power_mW"])
            # if fit_res is not None:
            #    fit_res.plot(ax=ax[r])
            r = r + 1
        # plt.savefig("test_twinning_peaks_{}.png".format(title))
        # print(df[['laser_power_mW','peak_intensity']])
        return LinearRegression().fit(
            df[[self.power_column]].values, df["peak_intensity"].values
        )

    def process(
        self, spe: SpectraFrame, source="spectrum", target="spectrum_harmonized"
    ):
        spe.multiply(self.correction_factor, source=source, target=target)
        spe.spe_area(
            source=target, target="area_harmonized", boundaries=self.boundaries
        )

    def _check_reference_band(self, source="spe_processed"):
        """Raise ValueError if reference_band_nm is outside the usable window of any processed spectrum.

        The usable window is min..max of x where y is finite, after the spectra were trimmed to the boundaries.
        """
        band = self.reference_band_nm
        for name, frame in (("reference", self.reference), ("twinned", self.twinned)):
            for index, row in frame.iterrows():
                spe = row[source]
                x = np.asarray(spe.x, dtype=float)
                y = np.asarray(spe.y, dtype=float)
                usable = np.isfinite(x) & np.isfinite(y)
                if not usable.any():
                    raise ValueError(
                        "No usable (finite) data inside the boundaries {} in the {} frame, row {}".format(
                            tuple(self.boundaries), name, index
                        )
                    )
                low, high = x[usable].min(), x[usable].max()
                if not (low <= band <= high):
                    raise ValueError(
                        "reference_band_nm={} is outside the usable window [{:.4g}, {:.4g}] "
                        "of the {} frame, row {} (boundaries {})".format(
                            band, low, high, name, index, tuple(self.boundaries)
                        )
                    )

    def _preprocess(self):
        """Trim, check the reference band, normalize by laser power and time, remove baseline, compute areas.

        Shared by derive_model() and validation_qhi().
        """
        self.reference.trim(
            boundaries=self.boundaries, source="spectrum", target="spe_processed"
        )
        self.twinned.trim(
            boundaries=self.boundaries, source="spectrum", target="spe_processed"
        )

        self._check_reference_band()

        self.normalize_by_laserpower_time(
            source="spe_processed", target="spe_processed"
        )

        self.reference.baseline_snip(source="spe_processed", target="spe_processed")
        self.twinned.baseline_snip(source="spe_processed", target="spe_processed")

        boundaries4area = self.boundaries
        self.reference.spe_area(
            target="area", boundaries=boundaries4area, source="spe_processed"
        )
        self.twinned.spe_area(
            target="area", boundaries=boundaries4area, source="spe_processed"
        )

    def derive_model(self):
        self._preprocess()

        model_reference = self.laser_power_regression(
            self.reference, no_fit=False, source="spe_processed"
        )
        self.linreg_reference = (model_reference.intercept_, model_reference.coef_[0])

        model_twinned = self.laser_power_regression(
            self.twinned, no_fit=False, source="spe_processed"
        )
        self.linreg_twinned = (model_twinned.intercept_, model_twinned.coef_[0])

        self.correction_factor = model_reference.coef_[0] / model_twinned.coef_[0]
        self.twinned["correction_factor"] = self.correction_factor
        self._model_derived = True

    @staticmethod
    def _check_qhi_min(qhi_min):
        if qhi_min is None:
            return
        try:
            finite = bool(np.isfinite(qhi_min))
        except TypeError:
            finite = False
        if not finite:
            raise ValueError("qhi_min must be a finite number or None, got {!r}".format(qhi_min))

    def validation_qhi(self, twinned, reference, min_pairs=None, qhi_min=None):
        """Q_HI for spectra NOT used to derive the correction factor (validation).

        The given replicate frames get the same preprocessing as in
        derive_model() (averaging, pairing, reference band check, trimming,
        normalization by laser power and time, baseline, area), then the
        existing correction factor is applied (it is not re-derived) and
        quality_factor() is evaluated.

        self.reference, self.twinned, correction_factor, qhi_mean and
        qhi_passed are not changed; the results are stored in
        self.validation_qhi_mean and self.validation_qhi_passed.

        Args:
            twinned (SpectraFrame): validation spectra of the twinned instrument (with replicates).
            reference (SpectraFrame): validation spectra of the reference instrument (with replicates).
            min_pairs (int, optional): see quality_factor().
            qhi_min (float, optional): see quality_factor(); the verdict goes to self.validation_qhi_passed.

        Raises:
            ValueError: if derive_model() has not been called, or for any
                condition rejected by the pairing, the reference band check or
                quality_factor().

        Returns:
            pandas.DataFrame: the quality_factor() result for the validation pairs.
        """
        if not self._model_derived:
            raise ValueError("Call derive_model() before validation_qhi()")
        if not np.isfinite(self.correction_factor):
            raise ValueError(
                "The correction factor is not finite ({}); cannot validate".format(
                    self.correction_factor
                )
            )
        self._check_qhi_min(qhi_min)
        # work on a shallow copy with other frames: self stays untouched
        work = copy.copy(self)
        work.twinned, work.reference = self._average_and_pair(twinned, reference)
        work._preprocess()
        work.process(work.twinned, source="spe_processed", target="spectrum_harmonized")
        result = work.quality_factor(min_pairs=min_pairs, qhi_min=qhi_min)
        self.validation_qhi_mean = work.qhi_mean
        self.validation_qhi_passed = work.qhi_passed
        return result

    def quality_factor(
        self,
        source_reference="area",
        source_twinned="area_harmonized",
        target="qhi",
        min_pairs=None,
        qhi_min=None,
    ):
        """Quality of harmonization (Q_HI), CWA18134 Formula 4.

        Computes Q_HI = 1 - |A_R - A_T| / A_R for each pair of (reference,
        twinned) spectra and their average, where A_R is the area under the
        reference spectrum and A_T the area under the CF-harmonized twinned
        spectrum. Q_HI = 1 means ideal harmonization, values above 0.9
        indicate very good harmonization. Q_HI is dimensionless.

        Requires derive_model() (which fills the source_reference areas) and
        process() (which fills the source_twinned harmonized areas) to have
        been called first. Rows are paired positionally, like
        normalize_by_laserpower_time, so both frames must have the same
        number of rows, one per laser power, in the same order. In
        power_column='laser_power_percent' mode the rows were already paired
        by the percent value in the constructor; otherwise the pairing is not
        checked against the laser power.

        Args:
            source_reference (str): column of the reference areas (A_R).
            source_twinned (str): column of the harmonized twinned areas (A_T).
            target (str): name of the Q_HI column in the result.
            min_pairs (int, optional): if given, the minimum number of power
                pairs required (CWA18134 6.2 asks for 5 laser powers); there
                is no default rule, so None only requires at least one pair.
            qhi_min (float, optional): if given, the threshold for the mean
                Q_HI; self.qhi_passed = bool(qhi_mean >= qhi_min), else
                self.qhi_passed is None. Must be finite.

        Raises:
            ValueError: if a column is missing, the frames differ in length
                or are empty, fewer than min_pairs pairs are present, any
                A_R is not finite and > 0, any A_T is not finite and >= 0
                (the offending row indices are named in the message), or
                qhi_min is not finite.

        Returns:
            pandas.DataFrame: one row per power pair with the paired areas
                and the Q_HI value; the average is also stored in
                self.qhi_mean. The power columns are laser_power_percent and
                laser_power_mW_reference/laser_power_mW_twinned, or only
                laser_power_percent in percent mode (no mW columns).
        """
        self._check_qhi_min(qhi_min)
        percent_mode = self.power_column == "laser_power_percent"
        if source_reference not in self.reference.columns:
            raise ValueError(
                "Column '{}' not found: call derive_model() before quality_factor()".format(
                    source_reference
                )
            )
        if source_twinned not in self.twinned.columns:
            raise ValueError(
                "Column '{}' not found: call process() before quality_factor()".format(
                    source_twinned
                )
            )
        for frame_name, frame, columns in (
            ("reference", self.reference, [self.power_column]),
            (
                "twinned",
                self.twinned,
                ["laser_power_percent"]
                if percent_mode
                else ["laser_power_mW", "laser_power_percent"],
            ),
        ):
            missing = [c for c in columns if c not in frame.columns]
            if missing:
                raise ValueError(
                    "Column(s) {} not found in the {} frame".format(missing, frame_name)
                )
        if len(self.reference) != len(self.twinned):
            raise ValueError(
                "Reference and twinned frames have {} and {} rows; rows are paired "
                "positionally, so both must have one row per laser power".format(
                    len(self.reference), len(self.twinned)
                )
            )
        n_pairs = len(self.reference)
        if n_pairs == 0:
            raise ValueError("No power pairs: reference and twinned frames are empty")
        if min_pairs is not None and n_pairs < min_pairs:
            raise ValueError(
                "Only {} power pairs, at least {} required".format(n_pairs, min_pairs)
            )
        areas_reference = pd.to_numeric(
            self.reference[source_reference], errors="coerce"
        ).to_numpy(dtype=float)
        areas_twinned = pd.to_numeric(
            self.twinned[source_twinned], errors="coerce"
        ).to_numpy(dtype=float)
        # NaN would silently drop out of mean(), so reject it explicitly
        bad_reference = [
            i
            for i, a in enumerate(areas_reference)
            if not (np.isfinite(a) and a > 0)
        ]
        if bad_reference:
            raise ValueError(
                "Reference area '{}' must be finite and > 0; offending rows {}".format(
                    source_reference, bad_reference
                )
            )
        bad_twinned = [
            i for i, a in enumerate(areas_twinned) if not (np.isfinite(a) and a >= 0)
        ]
        if bad_twinned:
            raise ValueError(
                "Twinned area '{}' must be finite and >= 0; offending rows {}".format(
                    source_twinned, bad_twinned
                )
            )
        rows = []
        for (_, row_reference), (_, row_twinned) in zip(
            self.reference.iterrows(), self.twinned.iterrows()
        ):
            area_reference = row_reference[source_reference]
            area_twinned = row_twinned[source_twinned]
            if percent_mode:
                powers = {"laser_power_percent": row_twinned["laser_power_percent"]}
            else:
                powers = {
                    "laser_power_percent": row_twinned["laser_power_percent"],
                    "laser_power_mW_reference": row_reference["laser_power_mW"],
                    "laser_power_mW_twinned": row_twinned["laser_power_mW"],
                }
            rows.append(
                {
                    **powers,
                    "area_reference": area_reference,
                    "area_twinned_harmonized": area_twinned,
                    target: 1 - abs(area_reference - area_twinned) / area_reference,
                }
            )
        result = pd.DataFrame(rows)
        self.qhi_mean = result[target].mean()
        self.qhi_passed = None if qhi_min is None else bool(self.qhi_mean >= qhi_min)
        return result

    def plot(self, ax=None, label=" ", **kwargs) -> np.ndarray:  # type: ignore[override]
        """Plot the evaluation; returns the array of the two panels (laser power regression, areas)."""
        if ax is None:
            fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        self._plot(ax, label=label, **kwargs)

        return ax

    def _plot(self, ax, **kwargs):
        A = self.reference
        B = self.twinned
        power = self.power_column
        power_label = "laser power, mW" if power == "laser_power_mW" else "laser power, %"
        regression_A = self.linreg_reference
        regression_B = self.linreg_twinned
        # fig, axes = plt.subplots(1,2, figsize=(10,4))
        ax[0].plot(A[power], A["peak_intensity"], "o", label=A["device_id"].unique())

        A_pred = A[power] * regression_A[1] + regression_A[0]
        ax[0].plot(
            A[power],
            A_pred,
            "-",
            label="{:.2e} * LP + {:.2e}".format(regression_A[1], regression_A[0]),
        )

        ax[0].plot(B[power], B["peak_intensity"], "+", label=B["device_id"].unique())

        # CWA18134 6.5(a): the twinned RRB intensities multiplied by the CF
        # should overlap the reference regression line across all powers.
        ax[0].plot(
            B[power],
            B["peak_intensity"] * self.correction_factor,
            "+",
            label="{} corrected".format(B["device_id"].unique()),
        )

        B_pred = B[power] * regression_B[1] + regression_B[0]
        ax[0].plot(
            B[power],
            B_pred,
            "-",
            label="{:.2e} * LP + {:.2e}".format(regression_B[1], regression_B[0]),
        )

        ax[0].set_ylabel("Peak intensity of the (fitted) peak @ 144cm-1")
        ax[0].set_xlabel(power_label)
        ax[0].legend()
        bar_width = 0.2  # Adjust this value to control the width of the groups
        bar_positions = np.arange(len(A["laser_power_percent"].values))
        ax[1].bar(
            bar_positions - bar_width,
            A["area"],
            width=bar_width,
            label=str(A["device_id"].unique()),
        )
        bar_positions = np.arange(len(B["laser_power_percent"].values))
        ax[1].bar(
            bar_positions,
            B["area"],
            width=bar_width,
            label=str(B["device_id"].unique()),
        )
        ax[1].bar(
            bar_positions + bar_width,
            B["area_harmonized"],
            width=bar_width,
            label="{} harmonized CF={:.2e}".format(
                B["device_id"].unique(), self.correction_factor
            ),
        )
        ax[1].set_ylabel("spectrum area")
        ax[1].set_xlabel("laser power, %")
        # Set the x-axis positions and labels (on this axes, not the current one)
        ax[1].set_xticks(bar_positions)
        ax[1].set_xticklabels([str(v) for v in B["laser_power_percent"]])
        ax[1].legend()
        ax[1].figure.tight_layout()
