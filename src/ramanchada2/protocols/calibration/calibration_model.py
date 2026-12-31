import datetime
import json
import pickle
import warnings

from typing import Dict, List, Literal, Optional

from matplotlib.axes import Axes

import ramanchada2.misc.constants as rc2const
from ramanchada2.misc.plot_style import style_of, subplots
from ramanchada2.misc.plottable import Plottable, legend_if_labelled
from ramanchada2.spectrum import Spectrum
from .calibration_component import ProcessingModel
from .figures import plot_silicon, plot_x_calibration
from .interpolators import InterpolatorMethod
from .xcalibration import (
    exclude_reference_lines,
    LazerZeroingComponent,
    MatchMethod,
    XCalibrationComponent,
)


class CalibrationModel(ProcessingModel, Plottable):
    nonmonotonic: Literal["ignore", "nan", "error", "drop"] = "nan"

    """
    A class representing a calibration model for Raman spectrum.
    """

    def __init__(self, laser_wl: int):
        """
        Initializes a CalibrationModel instance.

        Args:
            laser_wl:
                The wavelength of the laser used for calibration.

        Example:
        ```python
        # Create an instance of CalibrationModel
        import ramanchada2 as rc2
        import ramanchada2.misc.constants as rc2const
        from ramanchada2.protocols.calibration import CalibrationModel
        laser_wl=785
        calmodel = CalibrationModel.calibration_model_factory(
            laser_wl,
            spe_neon,
            spe_sil,
            neon_wl=rc2const.NEON_WL[laser_wl],
            find_kw={"wlen": 200, "width": 1},
            fit_peaks_kw={},
            should_fit=False,
        )
        # Store (optional)
        calmodel.save(modelfile)
        # Load (optional)
        calmodel = CalibrationModel.from_file(modelfile)
        # Apply to new spectrum
        calmodel.apply_calibration_x(
            spe_to_calibrate,
            spe_units="cm-1"
            )
        ```
        """
        super(ProcessingModel, self).__init__()
        super(Plottable, self).__init__()
        self.set_laser_wavelength(laser_wl)
        self.prominence_coeff = 3

    def set_laser_wavelength(self, laser_wl):
        """
        Sets the wavelength of the laser used for calibration.
        """
        self.clear()
        self.laser_wl = laser_wl

    def clear(self):
        """
        Clears the calibration model.
        """
        self.laser_wl = None
        self.components = []

    def save(self, filename):
        """
        Saves the calibration model to a file.

        ``.json`` extension writes the portable JSON representation (CWA 18133 §8 friendly,
        language independent); anything else keeps the legacy pickle format.
        """
        if str(filename).lower().endswith(".json"):
            with open(filename, "w", encoding="utf-8") as file:
                json.dump(self.to_dict(), file, indent=1)
        else:
            with open(filename, "wb") as file:
                pickle.dump(self, file)

    @staticmethod
    def from_file(filename):
        """
        Loads a calibration model from a file (.json portable format or legacy pickle).
        """
        if str(filename).lower().endswith(".json"):
            with open(filename, "r", encoding="utf-8") as file:
                return CalibrationModel.from_dict(json.load(file))
        with open(filename, "rb") as file:
            return pickle.load(file)

    def to_dict(self):
        """Portable (JSON-clean) representation of the full calibration model."""
        import ramanchada2
        return {
            "format": "ramanchada2-calmodel",
            "version": 1,
            "date": datetime.datetime.now().isoformat(timespec="seconds"),
            "ramanchada2_version": getattr(ramanchada2, "__version__", None),
            "laser_wl": int(self.laser_wl) if self.laser_wl is not None else None,
            "nonmonotonic": self.nonmonotonic,
            "prominence_coeff": getattr(self, "prominence_coeff", None),
            "components": [c.to_dict() for c in self.components],
        }

    @staticmethod
    def from_dict(data):
        """Reconstruct a CalibrationModel from :meth:`to_dict` output."""
        from .ycalibration import YCalibrationComponent
        component_classes = {
            "XCalibrationComponent": XCalibrationComponent,
            "LazerZeroingComponent": LazerZeroingComponent,
            "YCalibrationComponent": YCalibrationComponent,
        }
        if data.get("format") != "ramanchada2-calmodel":
            raise ValueError("Not a ramanchada2 calibration model dictionary")
        calmodel = CalibrationModel(data["laser_wl"])
        calmodel.nonmonotonic = data.get("nonmonotonic", "nan")
        if data.get("prominence_coeff") is not None:
            calmodel.prominence_coeff = data["prominence_coeff"]
        for cd in data.get("components", []):
            cls = component_classes.get(cd.get("type"))
            if cls is None:
                raise ValueError(f"Unknown calibration component type {cd.get('type')!r}")
            calmodel.components.append(cls.from_dict(cd))
        return calmodel

    def derive_model_x(
        self,
        spe_neon: Spectrum,
        spe_neon_units: str,
        ref_neon: Dict,
        ref_neon_units: str,
        spe_sil: Spectrum,
        spe_sil_units="cm-1",
        ref_sil=None,
        ref_sil_units="cm-1",
        find_kw=None,
        fit_kw=None,
        should_fit=False,
        match_method: MatchMethod = "qargmin2d",
        interpolator_method: InterpolatorMethod = "poly",
        extrapolate=True,
        exclude_lines: Optional[List[float]] = None,
    ):
        """
        Derives x-calibration models using Neon and Silicon spectra.

        ``exclude_lines`` is an optional list of Ne wavelengths (nm) to leave out of the
        reference, so they are neither matched nor used in the fit.
        """
        self.components.clear()
        if ref_neon_units is None:
            ref_neon_units = "nm"
        if spe_neon_units is None:
            spe_neon_units = "cm-1"
        if ref_sil is None:
            ref_sil = {520.45: 1}
        if fit_kw is None:
            fit_kw = {}
        # copy before adding "prominence", so the caller's dict is not modified
        find_kw = dict(find_kw) if find_kw is not None else {"wlen": 200, "width": 1}
        find_kw["prominence"] = spe_neon.y_noise_MAD() * self.prominence_coeff
        model_neon = self._derive_model_curve(
            spe_neon,
            rc2const.NEON_WL[self.laser_wl] if ref_neon is None else ref_neon,
            spe_units=spe_neon_units,
            ref_units=ref_neon_units,
            find_kw=find_kw,
            fit_peaks_kw=fit_kw,
            should_fit=should_fit,
            name="Neon calibration",
            match_method=match_method,
            interpolator_method=interpolator_method,
            extrapolate=extrapolate,
            exclude_lines=exclude_lines,
        )
        model_neon.nonmonotonic = self.nonmonotonic
        spe_sil_ne_calib = model_neon.process(
            spe_sil, spe_units=spe_sil_units, convert_back=False
        )

        find_kw["prominence"] = spe_sil_ne_calib.y_noise_MAD() * self.prominence_coeff
        model_si = self._derive_model_zero(
            spe_sil_ne_calib,
            ref=ref_sil,
            spe_units=model_neon.model_units,
            ref_units=ref_sil_units,
            find_kw=find_kw,
            fit_peaks_kw=fit_kw,
            should_fit=True,
            name="Si laser zeroing",
        )
        return (model_neon, model_si)

    def _derive_model_curve(
        self,
        spe: Spectrum,
        ref: Optional[Dict[float, float]] = None,
        spe_units="cm-1",
        ref_units="nm",
        find_kw=None,
        fit_peaks_kw=None,
        should_fit=False,
        name="X calibration",
        match_method: MatchMethod = "qargmin2d",
        interpolator_method: InterpolatorMethod = "poly",
        extrapolate=True,
        exclude_lines: Optional[List[float]] = None,
    ):
        """
        Derives the x-calibration component and appends it to the model.

        ``exclude_lines``: optional list of Ne wavelengths (nm) removed from the
        reference (a copy; the input ``ref`` / ``NEON_WL`` is never modified), so they
        are neither matched nor used in the fit. Lines matching nothing raise a warning.
        """
        if find_kw is None:
            find_kw = {}
        if fit_peaks_kw is None:
            fit_peaks_kw = {}
        reference_peaks = rc2const.NEON_WL[self.laser_wl] if ref is None else ref
        reference_peaks = exclude_reference_lines(
            reference_peaks, exclude_lines, ref_units, self.laser_wl
        )
        calibration_x = XCalibrationComponent(
            self.laser_wl,
            spe=spe,
            spe_units=spe_units,
            ref=reference_peaks,
            ref_units=ref_units,
            match_method=match_method,
            interpolator_method=interpolator_method,
            extrapolate=extrapolate,
        )
        calibration_x.nonmonotonic = self.nonmonotonic
        calibration_x.derive_model(
            find_kw=find_kw, fit_peaks_kw=fit_peaks_kw, should_fit=should_fit, name=name
        )
        self.components.append(calibration_x)
        return calibration_x

    def derive_model_curve(
        self,
        spe: Spectrum,
        ref=None,
        spe_units="cm-1",
        ref_units="nm",
        find_kw=None,
        fit_peaks_kw=None,
        should_fit=False,
        name="X calibration",
        match_method: MatchMethod = "qargmin2d",
        interpolator_method: InterpolatorMethod = "poly",
        extrapolate=True,
        exclude_lines: Optional[List[float]] = None,
    ):
        """
        Deprecated, use :meth:`derive_model_x`. ``exclude_lines`` is an optional list of
        Ne wavelengths (nm) left out of the reference (see ``_derive_model_curve``).
        """
        warnings.warn(
            message="Do not use directly. Use derive_model_x instead.",
            category=DeprecationWarning,
        )
        return self._derive_model_curve(
            spe=spe,
            ref=ref,
            spe_units=spe_units,
            ref_units=ref_units,
            find_kw=find_kw,
            fit_peaks_kw=fit_peaks_kw,
            should_fit=should_fit,
            name=name,
            match_method=match_method,
            interpolator_method=interpolator_method,
            extrapolate=extrapolate,
            exclude_lines=exclude_lines,
        )

    def _derive_model_zero(
        self,
        spe: Spectrum,
        ref=None,
        spe_units="nm",
        ref_units="cm-1",
        find_kw=None,
        fit_peaks_kw=None,
        should_fit=False,
        name="Laser zeroing",
        profile="Pearson4",
    ):
        if ref is None:
            ref = {520.45: 1}
        if find_kw is None:
            find_kw = {}
        if fit_peaks_kw is None:
            fit_peaks_kw = {}
        calibration_shift = LazerZeroingComponent(
            self.laser_wl, spe, spe_units, ref, ref_units
        )
        calibration_shift.profile = profile
        calibration_shift.derive_model(
            find_kw=find_kw, fit_peaks_kw=fit_peaks_kw, should_fit=should_fit, name=name
        )
        _laser_zeroing_component = None
        for i, item in enumerate(self.components):
            if isinstance(item, LazerZeroingComponent):
                self.components[i] = calibration_shift
                _laser_zeroing_component = self.components[i]
        if (
            _laser_zeroing_component is None
        ):  # LaserZeroing component should present only once
            self.components.append(calibration_shift)
        return calibration_shift

    def derive_model_zero(
        self,
        spe: Spectrum,
        ref=None,
        spe_units="nm",
        ref_units="cm-1",
        find_kw=None,
        fit_peaks_kw=None,
        should_fit=False,
        name="X Shift",
        profile="Pearson4",
    ):
        if find_kw is None:
            find_kw = {}
        if fit_peaks_kw is None:
            fit_peaks_kw = {}
        warnings.warn(
            message="Do not use directly. Use derive_model_x instead.",
            category=DeprecationWarning,
        )
        return self._derive_model_zero(
            spe=spe,
            ref=ref,
            spe_units=spe_units,
            ref_units=ref_units,
            find_kw=find_kw,
            fit_peaks_kw=fit_peaks_kw,
            should_fit=should_fit,
            name=name,
            profile=profile,
        )

    def apply_calibration_x(self, old_spe: Spectrum, spe_units="cm-1"):
        # neon calibration converts to nm
        # silicon calibration takes nm and converts back to cm-1 using laser zeroing
        new_spe = old_spe
        model_units = spe_units
        for model in self.components:
            # TODO: tbd find out if to convert units
            if model.enabled:
                new_spe = model.process(new_spe, model_units, convert_back=False)
                model_units = model.model_units
        return new_spe

    def plot(self, ax=None, label=" ", title=None, spe_sil=None, spe_units="cm-1", **kwargs) -> Axes:
        """Plot the matched neon peaks with the calibration curve, the correction and the residuals.

        Without ``ax`` a new figure is made, with ``spe_sil`` (silicon spectrum in ``spe_units``) also
        with a panel of the silicon band before and after the calibration. In given axes only the
        first panel, the matched peaks with the curve, is drawn.

        Returns:
            Axes: of the first panel; ``ax.figure.axes`` has all of them
        """
        neon = next((c for c in self.components if isinstance(c, XCalibrationComponent)), None)
        if ax is not None or neon is None:
            with style_of(ax):
                if ax is None:
                    fig, ax = subplots(figsize=(7.2, 3.2))
                self._plot(ax, **kwargs)
                legend_if_labelled(ax)
            return ax
        zero = next((c for c in self.components if isinstance(c, LazerZeroingComponent)), None)
        si_peak = None if zero is None or spe_sil is None else float(zero.model)
        axes = plot_x_calibration(neon, title=title, si_peak=si_peak, **kwargs)
        if zero is not None and "silicon" in axes:
            with style_of(axes["silicon"]):
                plot_silicon(spe_sil if spe_units == "cm-1" else None,
                             self.apply_calibration_x(spe_sil, spe_units=spe_units),
                             axes["silicon"], reference=float(next(iter(zero.ref))))
        return axes["matches"]

    def _plot(self, ax, **kwargs):
        for index, model in enumerate(self.components):
            model._plot(ax, **kwargs)
            break

    @staticmethod
    def calibration_model_factory(
        laser_wl,
        spe_neon: Spectrum,
        spe_sil: Spectrum,
        neon_wl=None,
        find_kw=None,
        fit_peaks_kw=None,
        should_fit=False,
        prominence_coeff=3,
        si_profile="Pearson4",
        match_method: MatchMethod = "qargmin2d",
        interpolator_method: InterpolatorMethod = "poly",
        extrapolate=True,
        exclude_lines: Optional[List[float]] = None,
    ):
        """
        Builds a CalibrationModel (neon x-calibration + silicon laser zeroing).

        ``exclude_lines``: optional list of Ne wavelengths (nm) to leave out of the
        neon reference, so they are neither matched nor used in the fit.
        """
        if neon_wl is None:
            neon_wl = rc2const.NEON_WL[laser_wl]
        # copy before adding "prominence", so the caller's dict is not modified
        find_kw = dict(find_kw) if find_kw is not None else {"wlen": 100, "width": 1}
        if fit_peaks_kw is None:
            fit_peaks_kw = {}
        calmodel = CalibrationModel(laser_wl)
        calmodel.prominence_coeff = prominence_coeff
        find_kw["prominence"] = spe_neon.y_noise_MAD() * calmodel.prominence_coeff

        model_neon = calmodel._derive_model_curve(
            spe=spe_neon,
            ref=neon_wl,
            spe_units="cm-1",
            ref_units="nm",
            find_kw=find_kw,
            fit_peaks_kw=fit_peaks_kw,
            should_fit=should_fit,
            name="Neon calibration",
            match_method=match_method,
            interpolator_method=interpolator_method,
            extrapolate=extrapolate,
            exclude_lines=exclude_lines,
        )
        spe_sil_ne_calib = model_neon.process(
            spe_sil, spe_units="cm-1", convert_back=False
        )
        find_kw["prominence"] = (
            spe_sil_ne_calib.y_noise_MAD() * calmodel.prominence_coeff
        )
        calmodel.derive_model_zero(
            spe=spe_sil_ne_calib,
            ref={520.45: 1},
            spe_units=model_neon.model_units,
            ref_units="cm-1",
            find_kw=find_kw,
            fit_peaks_kw=fit_peaks_kw,
            should_fit=True,
            name="Si calibration",
            profile=si_profile,
        )
        return calmodel
