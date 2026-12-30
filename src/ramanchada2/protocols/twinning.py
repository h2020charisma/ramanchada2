"""CHARISMA twinning protocol (CWA18134).

TwinningComponent derives the correction factor (CF) between a reference and
a twinned instrument (section 6), harmonizes the twinned spectra and, with
quality_factor(), evaluates the quality of harmonization Q_HI (Formula 4):
Q_HI = 1 - |A_R - A_T| / A_R per laser power pair, averaged over the pairs
(1 is ideal, above 0.9 very good). quality_factor() rejects non-finite or
non-positive reference areas, non-finite or negative twinned areas and empty
frames with a ValueError, and takes an optional min_pairs (CWA18134 6.2 asks
for 5 laser powers; no default rule is applied) and an optional qhi_min
threshold that yields a pass/fail verdict (qhi_passed).

Both instruments have to be calibrated (CWA18133) before.

    >>> cmp = TwinningComponent(twinned, reference, reference_band_nm=144, power_pairing="order", min_powers=5,
    ...                         peak_prominence_coeff=10, baseline={"method": "als", "lam": 1e5, "p": 0.001})
    >>> cmp.derive_model()                       # CF, harmonized spectra
    >>> cmp.quality_factor(qhi_min=0.9)          # Q_HI for each laser power
    >>> cmp.plot()                               # regression lines, verification, Q_HI
    >>> cmp.harmonize_sample(other_sample)       # section 7: use the CF for another sample

The normalized intensities of the twinned instrument (Formulas 1 and 2) belong to the laser
power of the reference instrument, so both regression lines are over that power (section 6.3).

Laser power pairs: the two instruments may use different laser powers. With
power_pairing="order" the lowest one is paired with the lowest and so on up to
the highest, with "percent" only equal percentages (within power_tolerance).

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
import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from ramanchada2.misc.plottable import Plottable
from ramanchada2.protocols.spectraframe import SpectraFrame
from ramanchada2.protocols.twinning_figures import plot_evaluation
from ramanchada2.spectrum import Spectrum

logger = logging.getLogger(__name__)

POWER_PAIRINGS = (None, "order", "percent")
BASELINE_METHODS = {
    "snip": "subtract_baseline_rc1_snip",
    "als": "subtract_baseline_rc1_als",
}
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


class NotTwinable(ValueError):
    """The spectra do not satisfy a prerequisite of CWA18134; the message says which."""


class NotEnoughPowers(NotTwinable):
    """Too few usable laser powers."""


def common_window(boundaries, *frames, source="spectrum"):
    """Part of the boundaries that every spectrum of every frame covers.

    Formula 4 compares areas, which has a meaning only for the same range.
    """
    low, high = boundaries
    for frame in frames:
        for spe in frame[source]:
            x = np.asarray(spe.x, dtype=float)
            x = x[np.isfinite(x) & np.isfinite(np.asarray(spe.y, dtype=float))]
            if not len(x):
                raise NotTwinable("A spectrum has no finite data")
            low, high = max(low, x.min()), min(high, x.max())
    return float(low), float(high)


def remove_baseline(frame, baseline, source="spe_processed", target="spe_processed"):
    """Remove the baseline of all spectra with the same algorithm and settings (CWA18134 6.3).

    The algorithms count in points, and instruments have e.g. between 0.4 and 5 cm-1 per point: the
    baseline is calculated on the spectrum interpolated to 1 cm-1 and subtracted from the measured points.

    Args:
        frame (SpectraFrame): changed in place.
        baseline (dict): "method" ("als" or "snip") and the arguments of its function, e.g.
            {"method": "als", "lam": 1e5, "p": 0.001} or {"method": "snip", "niter": 40}.
    """
    options = dict(baseline)
    method = options.pop("method", None)
    if method not in BASELINE_METHODS:
        raise ValueError(
            "baseline method must be one of {}, got {!r}".format(
                list(BASELINE_METHODS), method
            )
        )
    for index, row in frame.iterrows():
        spe = row[source]
        x = np.arange(spe.x[0], spe.x[-1] + 1)
        even = Spectrum(x=x, y=np.interp(x, spe.x, spe.y))
        background = even.y - getattr(even, BASELINE_METHODS[method])(**options).y
        flat = spe * 1.0
        flat.y = spe.y - np.interp(spe.x, x, background)
        frame.at[index, target] = flat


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

        qhi_lowest (float): Lowest Q_HI of the last quality_factor() call.

        window (tuple): Part of the boundaries that all spectra have, used for the areas (Formula 4 compares areas).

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
            10 starts the fit only from bands that stand out from the noise, which is faster and more robust.
        power_pairing (str, optional): None (default, see power_column), "order": the lowest laser power
            with the lowest and so on up to the highest (if one instrument has more, evenly spread ones are
            used), "percent": equal laser_power_percent. If a laser power was measured with several
            integration times, the longest one is used. paired_powers, unpaired_reference_powers and
            unpaired_twinned_powers tell what was paired.
        power_tolerance (float, optional): "percent" pairing: grid (%) to which the percentages are rounded.
        min_powers (int, optional): NotEnoughPowers is raised if fewer laser powers can be used (6.2 asks for 5).
        baseline (dict, optional): see remove_baseline(). None (default): SNIP with 40 iterations on the measured
            points, which is not the same criterion for spectra with different sampling.
    """

    # class level defaults, also valid for instances created without __init__
    power_column: str = "laser_power_mW"
    peak_prominence_coeff: float = 0.01
    qhi_mean: Optional[float] = None
    qhi_lowest: Optional[float] = None
    qhi_passed: Optional[bool] = None
    validation_qhi_mean: Optional[float] = None
    validation_qhi_passed: Optional[bool] = None
    _model_derived: bool = False
    power_pairing: Optional[str] = None
    power_tolerance: float = 0.0
    min_powers: Optional[int] = None
    baseline: Optional[dict] = None

    def __init__(
        self,
        twinned: SpectraFrame,
        reference: SpectraFrame,
        boundaries=None,
        reference_band_nm=144.0,
        grouping_cols=None,
        power_column="laser_power_mW",
        peak_prominence_coeff=0.01,
        power_pairing=None,
        power_tolerance=0.0,
        min_powers=None,
        baseline=None,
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
        if power_pairing not in POWER_PAIRINGS:
            raise ValueError(
                "power_pairing must be one of {}, got {!r}".format(
                    list(POWER_PAIRINGS), power_pairing
                )
            )
        if baseline is not None and baseline.get("method") not in BASELINE_METHODS:
            raise ValueError(
                "baseline method must be one of {}, got {!r}".format(
                    list(BASELINE_METHODS), baseline.get("method")
                )
            )
        self.power_column = power_column
        self.peak_prominence_coeff = coeff
        self.power_pairing = power_pairing
        self.power_tolerance = power_tolerance
        self.min_powers = min_powers
        self.baseline = baseline
        self.paired_powers: list = []
        self.unpaired_reference_powers: list = []
        self.unpaired_twinned_powers: list = []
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
        # part of the boundaries that all spectra have, set by derive_model()
        self.window = tuple(self.boundaries)
        self.linreg_reference = (None, None)
        self.linreg_twinned = (None, None)
        self.correction_factor: float = 1.0
        self.qhi_mean = None
        self.qhi_lowest = None
        self.qhi_passed = None
        self.validation_qhi_mean = None
        self.validation_qhi_passed = None
        self.reference_band_nm = reference_band_nm

    def _average_and_pair(self, twinned: SpectraFrame, reference: SpectraFrame):
        """Average the replicates; in percent mode also pair the rows by laser_power_percent.

        Returns (twinned, reference) as new SpectraFrame objects.
        """
        twinned_avg = self._average(twinned)
        reference_avg = self._average(reference)
        if self.power_pairing is not None:
            twinned_avg, reference_avg = self._pair_powers(twinned_avg, reference_avg)
        elif self.power_column == "laser_power_percent":
            twinned_avg, reference_avg = self._pair_by_percent(
                twinned_avg, reference_avg
            )
        elif len(twinned_avg) != len(reference_avg):
            raise NotTwinable(
                "Different number of laser powers, reference {} and twinned {}: set power_pairing".format(
                    len(reference_avg), len(twinned_avg)
                )
            )
        if len(reference_avg) < (self.min_powers or 1):
            raise NotEnoughPowers(
                "{} paired laser powers, at least {} required; unpaired powers (%): reference {}, twinned {}".format(
                    len(reference_avg),
                    self.min_powers or 1,
                    self.unpaired_reference_powers,
                    self.unpaired_twinned_powers,
                )
            )
        for name, frame in (("reference", reference_avg), ("twinned", twinned_avg)):
            power = pd.to_numeric(frame[self.power_column], errors="coerce")
            missing = int((~(np.isfinite(power) & (power > 0))).sum())
            if missing:
                raise NotTwinable(
                    "No {} > 0 for {} laser powers of the {} frame".format(
                        self.power_column, missing, name
                    )
                )
        return twinned_avg, reference_avg

    def _average(self, frame: SpectraFrame) -> SpectraFrame:
        """Average the replicates.

        If laser_power_mW is not a grouping column, because it was measured for each replicate, the
        average of the measured values is kept.
        """
        averaged = SpectraFrame(
            frame.average(grouping_cols=self.grouping_cols).reset_index(drop=True)
        )
        column = "laser_power_mW"
        if (
            self.power_column == column
            and column in frame.columns
            and column not in self.grouping_cols
        ):
            measured = pd.DataFrame(frame[self.grouping_cols]).assign(
                **{column: pd.to_numeric(frame[column], errors="coerce")}
            )
            averaged[column] = (
                measured.groupby(self.grouping_cols)[column].mean().to_numpy()
            )
        return averaged

    def _percent_keyed(self, frame):
        """Sorted by laser_power_percent, one row (the longest exposure) for each; the percentage in _key."""
        column = "laser_power_percent"
        if column not in frame.columns:
            raise ValueError("grouping_cols must contain '{}'".format(column))
        percent = pd.to_numeric(frame[column], errors="coerce").astype(float)
        if self.power_tolerance > 0:
            percent = (
                (percent / self.power_tolerance).round() * self.power_tolerance
            ).round(4)
        frame = pd.DataFrame(frame).assign(_key=percent.round(6))
        frame = frame.sort_values([column, self.power_column] if column != self.power_column else column)
        frame = frame.dropna(subset=["_key"]).reset_index(drop=True)
        keep = frame.groupby("_key")["time_ms"].idxmax()
        if len(keep) < len(frame):
            logger.info(
                "%d shorter exposure(s) at an already measured laser power are not used",
                len(frame) - len(keep),
            )
        return frame.loc[keep].reset_index(drop=True)

    def _pair_powers(self, twinned, reference):
        """Pair the laser powers by "order" or "percent"; returns frames with one row for each pair, ascending."""
        reference, twinned = (self._percent_keyed(f) for f in (reference, twinned))
        if self.power_pairing == "order":
            n_pairs = min(len(reference), len(twinned))
            frames, unpaired = [], []
            for frame in (reference, twinned):
                frame = frame.sort_values(self.power_column).reset_index(drop=True)
                # evenly spread, always with the lowest and the highest
                picked = np.linspace(0, len(frame) - 1, n_pairs).round().astype(int)
                unpaired.append(sorted(frame["_key"].drop(index=picked)))
                frames.append(frame.loc[picked].reset_index(drop=True))
            pairs = ["{:g}/{:g}".format(r, t) for r, t in zip(frames[0]["_key"], frames[1]["_key"])]
        else:
            common = sorted(set(reference["_key"]) & set(twinned["_key"]))
            frames = [f.loc[f["_key"].isin(common)].reset_index(drop=True) for f in (reference, twinned)]
            unpaired = [sorted(set(f["_key"]) - set(common)) for f in (reference, twinned)]
            pairs = common
        self.paired_powers = pairs
        self.unpaired_reference_powers, self.unpaired_twinned_powers = unpaired
        reference, twinned = (SpectraFrame(f.drop(columns="_key")) for f in frames)
        return twinned, reference

    @property
    def normalized_column(self):
        """Column with the laser power that the intensities belong to after Formula 1."""
        return self.power_column + "_normalized"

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
        """Formulas 1 and 2: twinned spectra as measured with the laser power and time of the reference."""
        power = self.power_column
        normalized = self.reference[power].astype(float).to_numpy()
        self.reference[self.normalized_column] = normalized
        self.twinned[self.normalized_column] = normalized
        for (_, row_reference), (index_twinned, row_twinned) in zip(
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
            logger.debug("No fit of the reference band: %s", err)
            return None, None, None

    def fit_reference_band(self, spe: Spectrum, boundaries=None, no_fit=False):
        """calc_peak_intensity(), repeated with other settings if it fails.

        The fit can fail for very small intensities (counts divided by the exposure time), so
        it is done on the spectrum scaled to 1. If it fails, it is repeated in slightly narrower ranges
        (the Voigt fit can abort for a very good spectrum) and then with a lower prominence (weak bands).
        """
        scale = float(np.nanmax(np.abs(spe.y)))
        if not (np.isfinite(scale) and scale > 0):
            return None, None, None
        if boundaries is None:
            boundaries = (self.reference_band_nm - 50, self.reference_band_nm + 50)
        low, high = boundaries
        coeff = self.peak_prominence_coeff
        for margin, prominence in ((0, coeff), (5, coeff), (10, coeff), (0, coeff / 2)):
            intensity, position, fit_res = self.calc_peak_intensity(
                spe * (1 / scale),  # type: ignore
                boundaries=(low + margin, high - margin),
                prominence_coeff=prominence,
                no_fit=no_fit,
            )
            if intensity is not None:
                return intensity * scale, position, fit_res
        return None, None, None

    def laser_power_regression(
        self, df: SpectraFrame, boundaries=None, no_fit=False, source="spectrum"
    ):
        """Regression line of the reference band intensity over the laser power (6.4).

        Laser powers where the band could not be fitted are not used; NotEnoughPowers is raised if
        fewer than min_powers (at least 2) are left.
        """
        # the intensities were normalized to the laser power of the reference instrument
        power = self.normalized_column if self.normalized_column in df else self.power_column
        for index, row in df.iterrows():
            peak_intensity, peak_position, _ = self.fit_reference_band(
                row[source], boundaries=boundaries, no_fit=no_fit
            )
            if peak_intensity is None:
                logger.warning(
                    "%s: no fit of the %g cm-1 band at %s %g, this laser power is not used",
                    row.get("device_id", row.get("provider", "")),
                    self.reference_band_nm,
                    power,
                    row[power],
                )
            df.at[index, "peak_intensity"] = np.nan if peak_intensity is None else peak_intensity
            df.at[index, "peak_position"] = np.nan if peak_position is None else peak_position
        fitted = df.dropna(subset=["peak_intensity"])
        required = max(2, self.min_powers or 0)
        if len(fitted) < required:
            raise NotEnoughPowers(
                "The reference band was fitted for {} laser powers, at least {} required".format(
                    len(fitted), required
                )
            )
        return LinearRegression().fit(
            fitted[[power]].astype(float).values, fitted["peak_intensity"].values
        )

    def r_squared(self, df):
        """R² of the regression line of self.reference or self.twinned."""
        fitted = df.dropna(subset=["peak_intensity"])
        if len(fitted) < 2:
            return float("nan")
        return float(
            np.corrcoef(
                fitted[self.normalized_column].astype(float),
                fitted["peak_intensity"].astype(float),
            )[0, 1]
            ** 2
        )

    def process(
        self, spe: SpectraFrame, source="spectrum", target="spectrum_harmonized"
    ):
        spe.multiply(self.correction_factor, source=source, target=target)
        spe.spe_area(source=target, target="area_harmonized", boundaries=self.window)

    def _check_reference_band(self, source="spe_processed"):
        """Raise NotTwinable if reference_band_nm is outside the usable window of any processed spectrum.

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
                    raise NotTwinable(
                        "No usable (finite) data inside the boundaries {} in the {} frame, row {}".format(
                            tuple(self.boundaries), name, index
                        )
                    )
                low, high = x[usable].min(), x[usable].max()
                if not (low <= band <= high):
                    raise NotTwinable(
                        "reference_band_nm={} is outside the usable window [{:.4g}, {:.4g}] "
                        "of the {} frame, row {} (boundaries {})".format(
                            band, low, high, name, index, tuple(self.boundaries)
                        )
                    )

    def _preprocess(self):
        """Trim, check the reference band, normalize by laser power and time, remove baseline, compute areas.

        Shared by derive_model() and validation_qhi().
        """
        frames = (self.reference, self.twinned)
        for frame in frames:
            frame.trim(boundaries=self.boundaries, source="spectrum", target="spe_processed")
        self._check_reference_band()
        self.window = common_window(self.boundaries, *frames)
        if not self.window[0] < self.reference_band_nm < self.window[1]:
            raise NotTwinable(
                "The reference band {:g} cm-1 is outside the range {:.0f}-{:.0f} cm-1 of both instruments".format(
                    self.reference_band_nm, *self.window
                )
            )
        for frame in frames:
            frame.trim(boundaries=self.window, source="spectrum", target="spe_processed")

        self.normalize_by_laserpower_time(source="spe_processed", target="spe_processed")

        for frame in frames:
            self._remove_baseline(frame)
            frame.spe_area(target="area", boundaries=self.window, source="spe_processed")

    def _remove_baseline(self, frame):
        if self.baseline is None:
            frame.baseline_snip(source="spe_processed", target="spe_processed")
        else:
            remove_baseline(frame, self.baseline)

    def derive_model(self):
        """Derive the CF (6.3, 6.4) and harmonize the twinned spectra: column spectrum_harmonized."""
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
        self.process(self.twinned, source="spe_processed", target="spectrum_harmonized")

    def summary(self):
        """The numbers of the twinning as a dict: regression lines, CF, Q_HI, range and laser power pairs."""
        qhi = None if self.qhi_mean is None else float(self.qhi_mean)
        return {
            "correction_factor": float(self.correction_factor),
            "slope_reference": float(self.linreg_reference[1]),
            "intercept_reference": float(self.linreg_reference[0]),
            "r2_reference": self.r_squared(self.reference),
            "slope_twinned": float(self.linreg_twinned[1]),
            "intercept_twinned": float(self.linreg_twinned[0]),
            "r2_twinned": self.r_squared(self.twinned),
            "qhi_mean": qhi,
            "qhi_min": self.qhi_lowest,
            "qhi_passed": self.qhi_passed,
            # without those where the fit of the band failed
            "n_powers": int(
                min(f["peak_intensity"].notna().sum() for f in (self.reference, self.twinned))
            ),
            "window": self.window,
            "paired_powers": list(self.paired_powers),
            "unpaired_reference_powers": list(self.unpaired_reference_powers),
            "unpaired_twinned_powers": list(self.unpaired_twinned_powers),
        }

    def harmonize_sample(self, twinned, reference=None):
        """Apply the CF to another sample of the twinned instrument (CWA18134 section 7).

        With a measurement of the same sample on the reference instrument the spectra are
        normalized to its laser power and integration time (Formulas 1 and 2) and Q_HI is calculated; if
        there are several, the one with the most light (power x time) is used. Without a reference they keep
        their own conditions: the result is what the reference would measure at the same power and time.

        Args:
            twinned (SpectraFrame): spectra of the sample on the twinned instrument (with replicates).
            reference (SpectraFrame, optional): the same sample on the reference instrument.

        Returns:
            (table, twinned, reference): DataFrame with one row for each measurement condition, the frame
                with the columns spe_processed, spectrum_harmonized and area_harmonized, and the frame
                with the one spectrum of the reference used (or None).
        """
        if not self._model_derived:
            raise ValueError("Call derive_model() before harmonize_sample()")
        power = self.power_column
        twinned = self._average(twinned)
        if reference is not None and len(reference):
            reference = self._average(reference)
            light = (reference[power] * reference["time_ms"]).astype(float).to_numpy()
            reference = SpectraFrame(reference.iloc[[light.argmax()]].reset_index(drop=True))
            frames = [twinned, reference]
        else:
            reference, frames = None, [twinned]
        window = common_window(self.window, *frames)
        if not window[0] < window[1]:
            raise NotTwinable("The spectra of the sample have no common range")
        for frame in frames:
            frame.trim(boundaries=window, target="spe_processed")
        power_twinned = twinned[power].astype(float).to_numpy()
        time_twinned = twinned["time_ms"].astype(float).to_numpy()
        power_harmonized, time_harmonized = power_twinned, time_twinned
        area_reference = np.nan
        if reference is not None:
            power_harmonized = np.full(len(twinned), float(reference[power].iloc[0]))
            time_harmonized = np.full(len(twinned), float(reference["time_ms"].iloc[0]))
            factors = power_harmonized / power_twinned * time_harmonized / time_twinned
            for index, factor in zip(twinned.index, factors):
                twinned.at[index, "spe_processed"] = twinned.at[index, "spe_processed"] * factor
        for frame in frames:
            self._remove_baseline(frame)
        if reference is not None:
            reference.spe_area(boundaries=window, source="spe_processed", target="area")
            area_reference = float(reference["area"].iloc[0])
        twinned.multiply(self.correction_factor, source="spe_processed", target="spectrum_harmonized")
        twinned.spe_area(boundaries=window, source="spectrum_harmonized", target="area_harmonized")
        area = twinned["area_harmonized"].to_numpy(dtype=float)
        table = pd.DataFrame(
            {
                "sample": twinned["sample"].to_numpy(),
                power + "_twinned": power_twinned,
                "time_ms_twinned": time_twinned,
                power + "_harmonized": power_harmonized,
                "time_ms_harmonized": time_harmonized,
                "correction_factor": self.correction_factor,
                "area_reference": area_reference,
                "area_twinned_harmonized": area,
                "qhi": 1 - np.abs(area_reference - area) / area_reference,
            }
        )
        return table, twinned, reference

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
        work.boundaries = self.window
        work.min_powers = None
        work.twinned, work.reference = work._average_and_pair(twinned, reference)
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

        Requires derive_model(), or process() for other spectra, to have been
        called first (they fill the areas). Rows are paired positionally, like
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
            if "laser_power_percent" in self.reference.columns:
                powers["laser_power_percent_reference"] = row_reference["laser_power_percent"]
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
        self.qhi_lowest = float(result[target].min())
        self.qhi_passed = None if qhi_min is None else bool(self.qhi_mean >= qhi_min)
        return result

    def plot(self, ax=None, label=" ", **kwargs) -> np.ndarray:  # type: ignore[override]
        """Plot the regression lines, the corrected intensities on the line of the reference and Q_HI.

        See `twinning_figures.plot_evaluation`, and the other figures of the CWA there. Returns the array of
        axes; in two axes of the caller Q_HI is not drawn.
        """
        return plot_evaluation(self, ax)

    def _plot(self, ax, **kwargs):
        plot_evaluation(self, ax)
