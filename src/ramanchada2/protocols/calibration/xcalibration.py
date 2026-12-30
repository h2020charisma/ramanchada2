import logging
import warnings
from typing import Dict, Literal

import numpy as np
import pandas as pd
from scipy.stats import median_abs_deviation
from ramanchada2.misc import constants as rc2const
from ramanchada2.misc.plot_style import COLORS, stem, unit_label
from ramanchada2.protocols.calibration import qmatch
from ramanchada2.protocols.calibration.interpolators import (
    CustomCubicSplineInterpolator,
    CustomPChipInterpolator,
    CustomPolyInterpolator,
    CustomRBFInterpolator,
    get_interpolator,
    InterpolatorMethod
)

from ramanchada2.misc.utils import find_closest_pairs_idx
from ramanchada2.misc.utils.ramanshift_to_wavelength import shift_cm_1_to_abs_nm

from ramanchada2.misc.utils.matchsets import (
    match_peaks_optimized, match_peaks_monotonic,
    match_peaks_monotonic_simple,
    match_peaks_cluster, match_peaks_ready_wrapper
)
from ramanchada2.spectrum import Spectrum
from .calibration_component import CalibrationComponent

logger = logging.getLogger(__name__)

EXCLUDE_LINE_TOL_NM = 0.05


def exclude_reference_lines(ref, exclude_lines, ref_units="nm", laser_wl=None):
    """Return a copy of ``ref`` without the lines listed in ``exclude_lines``.

    Args:
        ref: reference lines ``{position: intensity}``; never modified.
        exclude_lines: Ne line wavelengths in nm to leave out (absolute tolerance
            0.05 nm), or ``None``/empty to keep everything (``ref`` is returned as is).
        ref_units: ``"nm"`` or ``"cm-1"``, the units of the ``ref`` keys. For
            ``"cm-1"`` the keys are converted to nm (needs ``laser_wl``) only for the
            comparison; the returned keys keep their original values.
        laser_wl: laser wavelength in nm, required when ``ref_units`` is ``"cm-1"``.

    A requested line that matches nothing triggers a ``UserWarning``.
    """
    if exclude_lines is None or len(exclude_lines) == 0:
        return ref
    keys = np.array(list(ref.keys()), dtype=float)
    if ref_units == "cm-1":
        if laser_wl is None:
            raise ValueError("laser_wl is required to exclude lines from a cm-1 reference")
        keys_nm = shift_cm_1_to_abs_nm(keys, laser_wl)
    else:
        keys_nm = keys
    drop = np.zeros(len(keys), dtype=bool)
    unmatched = []
    for line in exclude_lines:
        hit = np.abs(keys_nm - float(line)) <= EXCLUDE_LINE_TOL_NM
        if not hit.any():
            unmatched.append(line)
        drop |= hit
    if unmatched:
        warnings.warn(
            f"exclude_lines {unmatched} (nm) matched no reference line "
            f"(tolerance {EXCLUDE_LINE_TOL_NM} nm)",
            UserWarning,
            stacklevel=2,
        )
    return {k: v for (k, v), d in zip(ref.items(), drop) if not d}


# Single source of truth for the peak-matching options offered across the calibration API.
MatchMethod = Literal[
    "qargmin2d", "argmin2d", "cluster", "assignment", "monotonic", "dynamicp"
]


class XCalibrationComponent(CalibrationComponent):
    def __init__(
        self,
        laser_wl,
        spe: Spectrum,
        ref: Dict[float, float],
        spe_units: Literal["cm-1", "nm", "pixel"] = "cm-1",
        ref_units: Literal["cm-1", "nm"] = "nm",
        sample="Neon",
        match_method: MatchMethod = "qargmin2d",
        interpolator_method: InterpolatorMethod = "poly",
        extrapolate=True,
    ):
        super(XCalibrationComponent, self).__init__(
            laser_wl, spe, spe_units, ref, ref_units, sample
        )
        self.spe_pos_dict = None
        self.match_method = match_method
        self.cost_function = None
        self.interpolator_method = interpolator_method
        self.extrapolate = extrapolate

    def to_dict(self):
        """Portable (JSON-clean) representation of the applied-model state.

        Derivation-time inputs (spe, fit_res, cost matrix) are not included; the matched
        anchors are kept as provenance so span/quality diagnostics survive the round-trip.
        """
        from .interpolators import interpolator_to_tagged_dict
        d = {
            "type": "XCalibrationComponent",
            "name": self.name,
            "enabled": bool(self.enabled),
            "laser_wl": int(self.laser_wl) if self.laser_wl is not None else None,
            "sample": self.sample,
            "spe_units": self.spe_units,
            "ref_units": self.ref_units,
            "model_units": self.model_units,
            "nonmonotonic": self.nonmonotonic,
            "extrapolate": bool(self.extrapolate),
            "match_method": self.match_method,
            "interpolator_method": self.interpolator_method,
            # JSON object keys are strings; keep float reference positions as pairs
            "ref": [[float(k), float(v)] for k, v in self.ref.items()] if self.ref else [],
            "model": interpolator_to_tagged_dict(self.model),
        }
        mp = getattr(self, "matched_peaks", None)
        if mp is not None and hasattr(mp, "columns") and {"spe", "reference"} <= set(mp.columns):
            inl = mp["inlier_mask"] if "inlier_mask" in mp.columns else [True] * len(mp)
            d["anchors"] = [
                [float(s), float(r), bool(i)]
                for s, r, i in zip(mp["spe"], mp["reference"], inl)
            ]
        return d

    @classmethod
    def from_dict(cls, d):
        from .interpolators import interpolator_from_tagged_dict
        obj = object.__new__(cls)  # __init__ requires a spectrum; rebuild state directly
        obj.laser_wl = d["laser_wl"]
        obj.spe = None
        obj.spe_units = d.get("spe_units")
        obj.ref = {k: v for k, v in d.get("ref", [])}
        obj.ref_units = d.get("ref_units")
        obj.name = d.get("name", "X calibration")
        obj.model = interpolator_from_tagged_dict(d["model"])
        obj.model_units = d.get("model_units", "nm")
        obj.peaks = None
        obj.sample = d.get("sample")
        obj.enabled = d.get("enabled", True)
        obj.fit_res = None
        obj.spe_pos_dict = None
        obj.cost_function = None
        obj.cost_matrix = None
        obj.nonmonotonic = d.get("nonmonotonic", "error")
        obj.extrapolate = d.get("extrapolate", True)
        obj.match_method = d.get("match_method", "qargmin2d")
        obj.interpolator_method = d.get("interpolator_method", "poly")
        anchors = d.get("anchors")
        obj.matched_peaks = (
            pd.DataFrame(anchors, columns=["spe", "reference", "inlier_mask"])
            if anchors else None
        )
        return obj

    def process(
        self,
        old_spe: Spectrum,
        spe_units: Literal["cm-1", "nm", "pixel"] = "cm-1",
        convert_back=False,
    ):
        new_spe = self.convert_units(old_spe, spe_units, self.model_units)
        logger.debug(
            "convert spe_units {} --> model units {}".format(
                spe_units, self.model_units
            )
        )
        if self.model is None:
            return new_spe
        elif self.enabled:
            if isinstance(self.model, float):
                new_spe.x = new_spe.x + self.model
            else:
                if isinstance(self.model, CustomPChipInterpolator):
                    new_spe.x = self.model(new_spe.x)
                elif isinstance(self.model, CustomPolyInterpolator):
                    new_spe.x = self.model(new_spe.x)
                elif isinstance(self.model, CustomRBFInterpolator):
                    new_spe.x = self.model(new_spe.x.reshape(-1, 1))
                    if not self.extrapolate:
                        min_train, max_train = self.model.y.min(), self.model.y.max()
                        # new_spe.x is the internal READ-ONLY array; np.array (unlike
                        # np.asarray) always copies, so the masking below is legal
                        _newx = np.array(new_spe.x, dtype=float)
                        out_of_bounds = (_newx < min_train) | (_newx > max_train)
                        _newx[out_of_bounds] = np.nan
                        new_spe.x = _newx

                elif isinstance(self.model, CustomCubicSplineInterpolator):
                    new_spe.x = self.model(new_spe.x)

                if np.any(np.diff(new_spe.x[np.isfinite(new_spe.x)]) <= 0):
                    if self.nonmonotonic == "error":
                        raise ValueError(f"Non-monotonic values detected (mode={self.nonmonotonic})")
                    elif (self.nonmonotonic == "nan") or (self.nonmonotonic == "drop"):
                        # this is a patch, mostly intended at extrapolation
                        # (np.array not np.asarray: new_spe.x is read-only, we mutate below)
                        _newx = np.array(new_spe.x, dtype=float)
                        is_nonmonotonic = np.diff(_newx, prepend=_newx[0]) <= 0
                        _newx[is_nonmonotonic] = np.nan
                        new_spe.x = _newx
                        if self.nonmonotonic == "drop":
                            new_spe = new_spe.dropna()
                        # we don't necessary ensure monotonicity by setting nans
                        if np.any(np.diff(new_spe.x[np.isfinite(new_spe.x)]) <= 0):
                            raise ValueError(f"Non-monotonic values detected (mode={self.nonmonotonic})")
        if convert_back:
            return self.convert_units(new_spe, self.model_units, spe_units)
        else:
            return new_spe

    def _reference_intensities(self):
        """Intensities of the reference lines for the plot; the matching uses ``ref`` as it is.

        ``NEON_WL`` has 1 for all lines, the tabulated relative intensities are shown instead.
        """
        values = np.array(list(self.ref.values()), dtype=float)
        if np.ptp(values) > 0:
            return values
        lines = np.array(list(self.ref.keys()), dtype=float)
        if self.ref_units == "cm-1":
            lines = shift_cm_1_to_abs_nm(lines, self.laser_wl)
        table = np.array(list(rc2const.NEON_INTENSITY.items()), dtype=float)
        distance = np.abs(lines[:, None] - table[None, :, 0])
        if (distance.min(axis=1) > EXCLUDE_LINE_TOL_NM).any():  # not (only) Ne lines of the table
            return values
        return table[distance.argmin(axis=1), 1]

    def _match_status(self, column, positions):
        """"matched", "rejected" (as an outlier) or "unmatched" for each of the positions."""
        status = np.full(len(positions), "unmatched", dtype=object)
        pairs = self.matched_peaks
        inlier = pairs["inlier_mask"] if "inlier_mask" in pairs.columns else [True]*len(pairs)
        for position, ok in zip(pairs[column], inlier):
            status[np.argmin(np.abs(positions - position))] = "matched" if ok else "rejected"
        return status

    def _plot(self, ax, **kwargs):
        ref_keys = np.array(list(self.ref.keys()))
        spe_keys = np.array(list(self.spe_pos_dict.keys()))

        # fit_peaks() converts the spectrum to ref_units before fitting, so
        # spe_pos_dict is already in ref_units (nm) -- except when spe_units
        # is "pixel", which has no physical conversion and is passed through
        # unconverted (see CalibrationComponent.convert_units). Only in that
        # case do the two series lack a shared physical scale, so only then
        # do we fall back to normalized [0, 1] positions for the overlay.
        pixel_case = self.spe_units == "pixel"

        if pixel_case:
            ref_plot_x = (ref_keys - ref_keys.min()) / (ref_keys.max() - ref_keys.min())
            spe_plot_x = (spe_keys - spe_keys.min()) / (spe_keys.max() - spe_keys.min())
        else:
            ref_plot_x = ref_keys
            spe_plot_x = spe_keys

        # relative to the strongest peak of each dataset
        ref_norm_y = self._reference_intensities()
        ref_norm_y = ref_norm_y / ref_norm_y.max()
        spe_norm_y = np.array(list(self.spe_pos_dict.values()), dtype=float)
        spe_norm_y = spe_norm_y / spe_norm_y.max()

        # measured peaks up, reference lines down
        unit = "pixel" if pixel_case else unit_label(self.ref_units)
        has_pairs = getattr(self, "matched_peaks", None) is not None and {
            "spe", "reference"} <= set(self.matched_peaks.columns)
        markers = dict(unmatched=dict(faint=True), rejected=dict(marker="x"), matched=dict())
        for column, keys, x, y, color in (
                ("spe", spe_keys, spe_plot_x, spe_norm_y, COLORS["measured"]),
                ("reference", ref_keys, ref_plot_x, -ref_norm_y, COLORS["fit"])):
            status = self._match_status(column, keys) if has_pairs else np.full(len(keys), "matched")
            for name, style in markers.items():
                if (status == name).any():
                    stem(ax, x[status == name], y[status == name], color=color, **style)
        if has_pairs:
            ax.text(0.98, 0.98, "● matched   × rejected as outlier   ○ not matched", transform=ax.transAxes,
                    va="top", ha="right", fontsize=8, color=COLORS["neutral"])
        ax.axhline(y=0, color=COLORS["reference"], linewidth=0.8)
        ax.set_xlabel("Normalized position" if pixel_case else f"Position / {unit}")
        ax.set_ylabel("Normalized intensity")

        # The names stand in free strips above and below the stems, a legend would cover peaks
        ax.set_ylim(-1.3, 1.3)
        ax.set_yticks([-1, -0.5, 0, 0.5, 1], labels=["1", "0.5", "0", "0.5", "1"])
        for y, name, keys, color, unit in (
                (0.98, f"{self.sample} peaks (measured)", spe_keys, COLORS["measured"], unit),
                (0.02, "Reference peaks", ref_keys, COLORS["fit"], unit_label(self.ref_units))):
            ax.text(0.02, y, f"{name}, {keys.min():.1f}–{keys.max():.1f} {unit}", transform=ax.transAxes,
                    va="top" if y > 0.5 else "bottom", fontsize=8, color=color)

    def _plot_peaks(self, ax, **kwargs):
        # self.model.peaks
        pass
        # fig, ax = plt.subplots(3,1,figsize=(12,4))
        # spe.plot(ax=ax[0].twinx(),label=spe_units)
        # spe_to_process.plot(ax=ax[1],label=ref_units)

    def derive_model(
        self, find_kw=None, fit_peaks_kw=None, should_fit=False, name=None
    ):
        if find_kw is None:
            find_kw = {"sharpening": None}
        if fit_peaks_kw is None:
            fit_peaks_kw = {}
        # convert to ref_units
        if self.spe_units == "pixel":
            logger.debug(self.spe_units)
            pass
        else:
            logger.debug(
                "[{}]: convert spe_units {} to ref_units {}".format(
                    self.name, self.spe_units, self.ref_units
                )
            )
        peaks_df = self.fit_peaks(find_kw, fit_peaks_kw, should_fit)
        x_spe, x_reference, x_distance, cost_matrix, df = match_peaks(
            self.spe_pos_dict, self.ref, self.spe_units, match_method=self.match_method)
        self.cost_matrix = cost_matrix
        self.matched_peaks = df
        # if df is None:
        #    self.matched_peaks = pd.DataFrame({
        #        'spe': x_spe,
        #        'reference': x_reference,
        #        'distances': x_distance
        #    })

        sum_of_differences = np.sum(np.abs(x_spe - x_reference)) / len(x_spe)
        logger.debug(
            "sum_of_differences original {} {}".format(
                sum_of_differences, self.ref_units
            )
        )
        if len(x_reference) == 1:
            _offset = x_reference[0] - x_spe[0]
            logger.debug(
                "ref {} sample {} offset {} {}".format(
                    x_reference[0],
                    x_spe[0],
                    _offset,
                    self.ref_units
                )
            )
            self.set_model(_offset, self.ref_units, peaks_df, name)
        else:
            try:
                interp = get_interpolator(
                    x_spe, x_reference,
                    interpolator_method=self.interpolator_method,
                )
                self.set_model(interp, self.ref_units, peaks_df, name)
            except Exception as err:
                logger.error(err)
                raise err

    def fit_peaks(self, find_kw, fit_peaks_kw, should_fit):
        spe_to_process = self.convert_units(self.spe, self.spe_units, self.ref_units)
        logger.debug("max x {} {}".format(max(spe_to_process.x), self.ref_units))
        fit_res, spe_pos_dict = fit_peaks(
            spe_to_process, find_kw, fit_peaks_kw, profile="Gaussian", should_fit=should_fit)
        self.spe_pos_dict = spe_pos_dict
        self.fit_res = fit_res
        return self.fit_res.to_dataframe_peaks()


class LazerZeroingComponent(CalibrationComponent):
    def __init__(
        self,
        laser_wl,
        spe: Spectrum,
        spe_units: Literal["cm-1", "nm"] = "nm",
        ref=None,
        ref_units: Literal["cm-1", "nm"] = "cm-1",
        sample="Silicon",
        profile="Pearson4",
    ):
        if ref is None:
            ref = {520.45: 1}
        super(LazerZeroingComponent, self).__init__(
            laser_wl, spe, spe_units, ref, ref_units, sample
        )
        self.profile = profile

    def derive_model(self, find_kw=None, fit_peaks_kw=None, should_fit=True, name=None):
        if find_kw is None:
            find_kw = {}
        if fit_peaks_kw is None:
            fit_peaks_kw = {}

        cand = self.spe.find_peak_multipeak(**find_kw)
        self.fit_res = self.spe.fit_peak_multimodel(
            profile=self.profile, candidates=cand, **fit_peaks_kw,
            bound_centers_to_group=True
        )

        df = self.fit_res.to_dataframe_peaks()
        # df = self.fitres2df(self.spe)
        # highest peak first
        logger.debug(f"{df.shape} {df.columns}")

        # df = df.sort_values(by='amplitude', ascending=False)
        if df.empty:
            raise Exception("No peaks found")
        else:
            df = df.sort_values(by="height", ascending=False)
            if "position" in df.columns:
                zero_peak_nm = df.iloc[0]["position"]
            elif "center" in df.columns:
                zero_peak_nm = df.iloc[0]["center"]
            else:
                raise ValueError(
                    f"Peak fit results have neither 'position' nor 'center' column: {list(df.columns)}"
                )
            # https://www.elodiz.com/calibration-and-validation-of-raman-instruments/
            zero_peak_cm1 = self.zero_nm_to_shift_cm_1(
                zero_peak_nm, zero_peak_nm, list(self.ref.keys())[0]
            )
            self.set_model(
                zero_peak_nm,
                "nm",
                df,
                "Laser zeroing using {} nm {} cm¯¹ ({}) ".format(
                    zero_peak_nm, zero_peak_cm1, self.profile
                ),
            )
            logger.info(f"{self.name} peak {self.profile} at {zero_peak_nm} nm")
        # laser_wl should be calculated  based on the peak position and set instead of the nominal

    def zero_nm_to_shift_cm_1(self, wl, zero_pos_nm, zero_ref_cm_1=520.45):
        return 1e7 * (1 / zero_pos_nm - 1 / wl) + zero_ref_cm_1

    # we do not do shift (as initially implemented)
    # just convert the spectrum nm->cm-1 using the Si measured peak in nm and reference in cm-1
    # https://www.elodiz.com/calibration-and-validation-of-raman-instruments/
    def process(
        self,
        old_spe: Spectrum,
        spe_units: Literal["cm-1", "nm"] = "nm",
        convert_back=False,
    ):
        wl_si_ref = list(self.ref.keys())[0]
        logger.debug(f"{self.name}, process, {self.model}, {wl_si_ref}")
        new_x = self.zero_nm_to_shift_cm_1(old_spe.x, self.model, wl_si_ref)
        new_spe = Spectrum(x=new_x, y=old_spe.y, metadata=old_spe.meta)
        # new_spe = old_spe.lazer_zero_nm_to_shift_cm_1(self.model, wl_si_ref)
        # print("old si", old_spe.x)
        # print("new si", new_spe.x)
        return new_spe

    def _plot(self, ax, **kwargs):
        # spe_sil.plot(label="{} original".format(si_tag),ax=ax)
        # spe_sil_calib.plot(ax = ax,label="{} laser zeroed".format(si_tag),fmt=":")
        # ax.set_xlim(520.45-50,520.45+50)
        # ax.set_xlabel("cm-1")
        pass

    def to_dict(self):
        """Portable (JSON-clean) representation: the model is the Si peak position in nm."""
        return {
            "type": "LazerZeroingComponent",
            "name": self.name,
            "enabled": bool(self.enabled),
            "laser_wl": int(self.laser_wl) if self.laser_wl is not None else None,
            "sample": self.sample,
            "spe_units": self.spe_units,
            "ref_units": self.ref_units,
            "model_units": self.model_units,
            "profile": self.profile,
            "ref": [[float(k), float(v)] for k, v in self.ref.items()] if self.ref else [],
            "model": float(self.model),
        }

    @classmethod
    def from_dict(cls, d):
        obj = object.__new__(cls)  # __init__ requires a spectrum; rebuild state directly
        obj.laser_wl = d["laser_wl"]
        obj.spe = None
        obj.spe_units = d.get("spe_units", "nm")
        obj.ref = {k: v for k, v in d.get("ref", [])} or {520.45: 1}
        obj.ref_units = d.get("ref_units", "cm-1")
        obj.name = d.get("name", "Laser zeroing")
        obj.model = float(d["model"])
        obj.model_units = d.get("model_units", "nm")
        obj.peaks = None
        obj.sample = d.get("sample", "Silicon")
        obj.enabled = d.get("enabled", True)
        obj.fit_res = None
        obj.profile = d.get("profile", "Pearson4")
        return obj


def match_peaks(spe_pos_dict, ref_dict, spe_units, match_method="qargmin2d",
                auto_reduce_degree=False):
    """
    ``auto_reduce_degree`` is passed through to
    ``qmatch.robust_poly_residual_filter`` (default ``False``: no behaviour
    change for the neon calibration path, which has enough reference lines for
    the degree-2 RANSAC filter to be reliable). Set ``True`` for sparse
    reference sets (e.g. CAL/PST verification, a handful of points) where a
    degree-2 fit is not statistically well-determined; see that function's
    docstring.
    """
    _match_method = match_method
    if spe_units == "pixel" and match_method != "qargmin2d":
        _match_method = "dynamicp"
    logger.debug(f"{_match_method} spe_pos_dict {spe_pos_dict}, \nref {ref_dict}")
    if _match_method == "cluster":
        x_spe, x_reference, x_distance, _ = match_peaks_cluster(
            spe_pos_dict, ref_dict,
            # _filter_range = self.spe_units != "pixel"
        )
        x_inliers, y_inliers, inlier_mask = qmatch.robust_poly_residual_filter(
            x_spe, x_reference, n_sigma=3, auto_reduce_degree=auto_reduce_degree
        )
        logger.debug(f"Outliers found {len(x_spe)-len(x_inliers)}")
        cost_matrix = None
        df = pd.DataFrame(
            {
                "spe": x_spe,
                "reference": x_reference,
                "distances": x_spe - x_reference,
                "inlier_mask": inlier_mask
            }
        )
        return x_inliers, y_inliers, x_inliers-y_inliers, cost_matrix, df
    elif _match_method == "dynamicp":
        x_spe, x_reference, cost_matrix, df = match_peaks_ready_wrapper(
            spe_pos_dict, ref_dict,
        )
        x_inliers, y_inliers, inlier_mask = qmatch.robust_poly_residual_filter(
            x_spe, x_reference, n_sigma=3, auto_reduce_degree=auto_reduce_degree
        )
        df["inlier_mask"] = inlier_mask
        logger.debug(f"Outliers found {len(x_spe)-len(x_inliers)}")
        return x_inliers, y_inliers, x_inliers - y_inliers, cost_matrix, df
    elif _match_method == "qargmin2d":
        x = np.array(list(spe_pos_dict.keys()))
        y = np.array(list(ref_dict.keys()))
        if spe_units == "pixel":
            x_idx, y_idx = qmatch.find_closest_pairs_quantile_idx(x, y, n_sigma=3)
        else:
            x_idx, y_idx = find_closest_pairs_idx(x, y)
        x_spe = x[x_idx]
        x_reference = y[y_idx]
        # Sort by x
        idx = np.argsort(x_spe)
        x_spe = x_spe[idx]
        x_reference = x_reference[idx]
        # iterative_linear_filter
        x_inliers, y_inliers, inlier_mask = qmatch.robust_poly_residual_filter(
            x_spe, x_reference, n_sigma=3, auto_reduce_degree=auto_reduce_degree
        )
        logger.debug(f"Outliers found {len(x_spe)-len(x_inliers)}")
        df = pd.DataFrame(
            {
                "spe": x_spe,
                "reference": x_reference,
                "distances": x_spe - x_reference,
                "inlier_mask": inlier_mask
            }
        )
        return x_inliers, y_inliers, x_inliers-y_inliers, None, df
    elif _match_method == "argmin2d":
        x = np.array(list(spe_pos_dict.keys()))
        y = np.array(list(ref_dict.keys()))
        x_idx, y_idx = find_closest_pairs_idx(x, y)
        x_spe = x[x_idx]
        x_reference = y[y_idx]
        df = pd.DataFrame(
            {
                "spe": x_spe,
                "reference": x_reference,
                "distances": x_spe - x_reference,
                "inlier_mask": True
            }
        )
        return x_spe, x_reference, x_spe - x_reference, None, df
    elif _match_method == "assignment":  # https://en.wikipedia.org/wiki/Hungarian_algorithm
        try:
            x_spe, x_reference, x_distance, cost_matrix, df = match_peaks_optimized(
                spe_pos_dict=spe_pos_dict,
                ref=ref_dict,
                tolerance=100, relative=False, weight_intensity=0.9
            )
            return x_spe, x_reference, x_distance, cost_matrix, df
        except Exception as err:
            logger.warning(f"{err} Reverting to monotonic match")
            x_spe, x_reference, x_distance,  df = match_peaks_monotonic(
                spe_pos_dict=spe_pos_dict,
                ref=ref_dict,
                tolerance=None, relative=False, weight_intensity=0.25
            )
            return x_spe, x_reference, x_distance, None, df
    else:  # self.match_method == "monotonic":
        try:
            x_spe, x_reference, x_distance,  df = match_peaks_monotonic_simple(
                spe_pos_dict=spe_pos_dict,
                ref=ref_dict,
                tolerance=100,
                relative=False,
                weight_intensity=.5
            )
            x_inliers, y_inliers, inlier_mask = qmatch.robust_poly_residual_filter(
                x_spe, x_reference, n_sigma=3, auto_reduce_degree=auto_reduce_degree
            )
            df["inlier_mask"] = inlier_mask
            logger.debug(f"Outliers found {len(x_spe)-len(x_inliers)}")
            return x_inliers, y_inliers, x_inliers-y_inliers, None, df
        except Exception as err:
            raise err


def _noise_mad_finite(spe):
    """Same as ``spe.y_noise_MAD()`` but computed on the finite samples only."""
    y = np.asarray(spe.y, dtype=float)
    return median_abs_deviation(np.diff(y[np.isfinite(y)]))


def fit_peaks(spe_to_process, find_kw, fit_peaks_kw, profile="Gaussian", should_fit=True,
              prominence_coeff=None):

    fit_res = None

    # instead of fit_peak_positions - we don't want movmin here
    # baseline removal might be done during preprocessing
    center_err_threshold = 0.5
    find_kw = {**(find_kw or {}), "sharpening": None}  # don't mutate the caller's dict
    if prominence_coeff is not None and "prominence" not in find_kw:
        noise = _noise_mad_finite(spe_to_process)
        if np.isfinite(noise):
            find_kw["prominence"] = prominence_coeff * noise
        else:
            logger.warning("noise of the spectrum is not finite; prominence_coeff ignored")
    cand = spe_to_process.find_peak_multipeak(**find_kw)
    # print(cand.get_ampl_pos_fwhm())

    fit_res = spe_to_process.fit_peak_multimodel(
        profile=profile, candidates=cand, **fit_peaks_kw, no_fit=not should_fit,
        bound_centers_to_group=True
    )
    if should_fit:
        pos, amp = fit_res.center_amplitude(threshold=center_err_threshold)
        if len(pos) == 0:
            # noisy spectrum / non-converged fit: no center passed the stderr threshold.
            # Fall back to the candidate positions (same as should_fit=False) so the
            # spectrum stays in the analysis instead of crashing the caller.
            logger.warning(
                f"no fitted peak passed center_err_threshold={center_err_threshold}; "
                "falling back to candidate positions")
            spe_pos_dict = cand.get_pos_ampl_dict()
        else:
            spe_pos_dict = dict(zip(pos, amp))
    else:
        spe_pos_dict = cand.get_pos_ampl_dict()
    return fit_res, spe_pos_dict


def match_peaks4analysis(
        spectra, ref=None, spe_units="nm",
        find_kw=None, fit_peaks_kw=None, profile="Gaussian", should_fit=True,
        match_method="qargmin2d",
        stages=["1.original"], auto_reduce_degree=False,
        prominence_coeff=None, max_distance=None):
    """
    ``find_kw`` is passed to the peak finder for **all** spectra in ``spectra``
    (the same dict, whatever their scale), so a fixed ``prominence`` in it is
    rarely appropriate for spectra of different stages; see ``prominence_coeff``.

    ``auto_reduce_degree`` (default ``False``) is passed through to
    ``match_peaks``: set ``True`` when ``ref`` is a sparse reference set (e.g.
    CAL/PST verification with a handful of certified positions) so the
    degree-2 RANSAC outlier filter automatically falls back to a lower degree
    rather than running underdetermined; see
    ``qmatch.robust_poly_residual_filter``.

    ``prominence_coeff`` (default ``None``: no change) sets the prominence of
    the peak finder separately for each spectrum (i.e. for each stage, on the
    spectrum actually searched) as ``prominence_coeff * y_noise_MAD()``, where
    the noise is computed after dropping non-finite values. An explicit
    ``prominence`` in ``find_kw`` takes precedence.

    ``max_distance`` (default ``None``: no change) is the largest allowed
    ``|spe - reference|`` in ``spe_units``. A farther pair stays in the returned
    DataFrame, but with ``inlier_mask=False``, so references whose peak was not
    found remain visible. The distance check is applied to the result of
    ``match_peaks`` (the pairing itself is not changed).
    """
    if spectra is None or ref is None:
        return None
    matched_peaks = None
    for spe, stage in list(zip(spectra, stages)):
        fit_res, spe_pos_dict = fit_peaks(
            spe, find_kw, fit_peaks_kw, profile=profile, should_fit=should_fit,
            prominence_coeff=prominence_coeff)
        _x, _ref, _, _, df_calib = match_peaks(
            spe_pos_dict, ref, spe_units=spe_units, match_method=match_method,
            auto_reduce_degree=auto_reduce_degree)
        if max_distance is not None and len(df_calib) > 0:
            too_far = (df_calib["spe"] - df_calib["reference"]).abs() > max_distance
            df_calib["inlier_mask"] = (
                df_calib["inlier_mask"] if "inlier_mask" in df_calib else True
            ) & ~too_far
        df_calib["match_mode"] = match_method
        df_calib["before_after"] = stage
        matched_peaks = df_calib if matched_peaks is None else pd.concat([matched_peaks, df_calib])
    return matched_peaks
