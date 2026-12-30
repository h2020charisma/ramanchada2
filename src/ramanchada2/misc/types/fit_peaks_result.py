import re
from collections import UserList, defaultdict
from typing import List

import numpy as np
import pandas as pd
from lmfit.minimizer import MinimizerResult
from lmfit.model import Model, ModelResult, Parameters
from scipy.optimize import minimize_scalar

from ..plot_style import COLORS
from ..plottable import Plottable
from .peak_candidates import ListPeakCandidateMultiModel
from ramanchada2.spectrum.spectrum import Spectrum


def _unfitted_func(x):
    return x


def make_unfitted_group() -> ModelResult:
    """Placeholder for a candidate group that was not fitted.

    It is a ``ModelResult`` without any parameters, so it contributes nothing to
    ``centers``, ``fwhm``, ``amplitudes``, ``center_amplitude``, ``to_dataframe*``
    while keeping the group index aligned with the candidates.
    """
    params = Parameters()
    modres = ModelResult(Model(_unfitted_func, None), params)
    # `values` (used by the FitPeaksResult properties) reads the params of `result`
    modres.result = MinimizerResult()
    modres.result.params = params
    # needed to evaluate the model when the result is restored by `loads`
    modres.userkws = {'x': np.array([])}
    modres.userargs = (np.array([]),)
    modres.init_values = {}
    return modres


def is_unfitted_group(group) -> bool:
    """True for a placeholder created by `make_unfitted_group` (also after dumps/loads)."""
    return len(group.params) == 0


# lmfit functions of the skewed profiles without a `position` parameter, and their skew parameter.
# By name of the function: a component restored by `loads` is a plain Model, not e.g. a SkewedVoigtModel.
_SKEW_PARAMETER = {'skewed_gaussian': 'gamma', 'skewed_voigt': 'skew'}


def _maximum(component, params):
    """x of the maximum (mode) of a skewed peak; there is no formula for it, so it is searched numerically."""
    prefix = component.prefix
    center = params[prefix + 'center'].value
    func_name = component.func.__name__
    if params[prefix + _SKEW_PARAMETER[func_name]].value == 0:
        return center  # symmetric
    width = 3*abs(params[prefix + 'sigma'].value)
    if func_name == 'skewed_voigt':
        width += 3*abs(params[prefix + 'gamma'].value)
    x = np.linspace(center - width, center + width, 601)
    best = x[np.argmax(component.eval(params, x=x))]
    step = x[1] - x[0]
    # relative to `best`: the tolerance of the search is relative to the size of its variable
    res = minimize_scalar(lambda dx: -component.eval(params, x=np.array([best + dx]))[0],
                          bounds=(-step, step), method='bounded', options=dict(xatol=1e-6*step))
    return best + res.x


def _maximum_with_stderr(group, component):
    """`_maximum` and its standard error, propagated from the covariance of the fit (None without it)."""
    value = _maximum(component, group.params)
    covar = getattr(group, 'covar', None)
    if covar is None:
        return value, None
    grad = np.zeros(len(group.var_names))
    for i, name in enumerate(group.var_names):
        delta = 0.1*np.sqrt(covar[i, i])
        if not name.startswith(component.prefix) or not delta > 0:
            continue
        shifted = []
        for sign in (1, -1):
            params = group.params.copy()
            params[name].set(value=group.params[name].value + sign*delta, min=-np.inf, max=np.inf)
            shifted.append(_maximum(component, params))
        grad[i] = (shifted[0] - shifted[1])/(2*delta)
    return value, float(np.sqrt(grad @ covar @ grad))


class FitPeaksResult(UserList, Plottable):
    def valuesdict(self):
        ret = dict()
        for i in self:
            ret.update(i.params.valuesdict())
        return ret

    @property
    def locations(self):
        return np.array([v for peak in self for k, v in peak.values.items() if k.endswith('center')])

    @property
    def centers(self):
        return np.array([v for peak in self for k, v in peak.values.items() if k.endswith('center')])

    @property
    def fwhm(self):
        return np.array([v for peak in self for k, v in peak.values.items() if k.endswith('fwhm')])

    def boundaries(self, n_sigma=5):
        bounds = list()
        for group in self:
            if is_unfitted_group(group):
                bounds.append((np.nan, np.nan))
                continue
            # around the peak maximum: `position` of Pearson4, `center` of the other profiles
            values = group.values
            pos = np.array([values.get(k[:-len('center')] + 'position', v)
                            for k, v in values.items() if k.endswith('center')])
            sig = np.array([v for k, v in group.values.items() if k.endswith('fwhm')])
            sig /= 2.35
            sig *= n_sigma
            bounds.append((np.min(pos - sig), np.max(pos+sig)))
        return bounds

    def center_amplitude(self, threshold):
        # reshape keeps the result unpackable as ``pos, amp = ...`` even when no peak
        # passes the stderr threshold (a bare .T on an empty list has shape (0,))
        return np.array([
            (v.value, peak.params[k[:-6] + 'amplitude'].value)
            for peak in self
            for k, v in peak.params.items()
            if k.endswith('center')
            if hasattr(v, 'stderr') and v.stderr is not None and v.stderr < threshold
        ]).reshape(-1, 2).T

    def position_amplitude(self, threshold):
        """Positions of the peak maxima and amplitudes, for peaks with position stderr below ``threshold``.

        The maximum of a skewed peak is not at its ``center`` (see `center_amplitude`). Pearson4
        reports it as ``position``; for Skewed Gaussian and Skewed Voigt it is calculated from the
        fitted peak. The other profiles are symmetric, their maximum is the ``center``.

        ``threshold=None`` gives all peaks, also those without stderr, in the order of the rows of
        `to_dataframe_peaks`.
        """
        ret = list()
        for group in self:
            # of the model: unfitted groups and results restored by `loads` have no group.components
            components = {c.prefix: c for c in group.model.components}
            for k in group.params:
                if not k.endswith('center'):
                    continue
                prefix = k[:-len('center')]
                component = components[prefix]
                if component.func.__name__ in _SKEW_PARAMETER:
                    value, stderr = _maximum_with_stderr(group, component)
                else:
                    par = group.params.get(prefix + 'position', group.params[k])
                    value, stderr = par.value, par.stderr
                if threshold is None or (stderr is not None and stderr < threshold):
                    ret.append((value, group.params[prefix + 'amplitude'].value))
        return np.array(ret).reshape(-1, 2).T

    @property
    def centers_err(self):
        return np.array([
            (v.value, v.stderr)
            for peak in self
            for k, v in peak.params.items()
            if k.endswith('center')
            if hasattr(v, 'stderr') and v.stderr is not None
            ])

    @property
    def fwhms(self):
        return np.array([v for peak in self for k, v in peak.values.items() if k.endswith('fwhm')])

    @property
    def amplitudes(self):
        return np.array([v for peak in self for k, v in peak.values.items() if k.endswith('amplitude')])

    def dumps(self):
        return [peak.dumps() for peak in self]

    @classmethod
    def loads(cls, json_str: List[str]):
        self = cls()
        for p in json_str:
            params = Parameters()
            modres = ModelResult(Model(lambda x: x, None), params)
            self.append(modres.loads(p))
        return self

    def _plot(self, ax, peak_candidate_groups=None, individual_peaks=False, xarr=None,
              label=None,
              **kwargs):
        # The fitted curve: one color for all groups and one entry in the legend.
        # Individual peaks: a color and an entry per group, ``label`` is not used.
        curve_label = label
        if not {'color', 'c'} & set(kwargs) and not individual_peaks:
            kwargs['color'] = COLORS['fit']

        def group_plot(x, fitres, label=''):
            if individual_peaks:
                color = None
                for component in fitres.eval_components(x=x).values():
                    line, = ax.plot(x, component, color=color,
                                    label=(label if color is None else None),
                                    **kwargs)
                    color = line.get_c()
            else:
                nonlocal curve_label
                ax.plot(x, fitres.eval(x=x), label=curve_label, **kwargs)
                curve_label = None

        if peak_candidate_groups is None:
            for group_i, (bound, fitres) in enumerate(zip(self.boundaries(), self)):
                if is_unfitted_group(fitres):
                    continue
                x = np.linspace(*bound, 200)
                group_plot(x, fitres, label=f'group {group_i}')
        elif isinstance(peak_candidate_groups, ListPeakCandidateMultiModel):
            for group_i, (cand, fitres) in enumerate(zip(peak_candidate_groups, self)):
                if is_unfitted_group(fitres):
                    continue
                x = np.linspace(*cand.boundaries, 2000)
                group_plot(x, fitres, label=f'group {group_i}')
        else:
            for group_i, fitres in enumerate(self):
                if is_unfitted_group(fitres):
                    continue
                left, right = peak_candidate_groups[group_i].boundaries(n_sigma=3)
                x = np.linspace(left, right, 100)
                group_plot(x, fitres, label=f'group {group_i}')

    def to_dataframe(self):
        return pd.DataFrame(
            [
                dict(name=f'g{group:02d}_{key}', value=val.value, stderr=val.stderr)
                for group, res in enumerate(self)
                for key, val in res.params.items()
            ],
            columns=['name', 'value', 'stderr'],
        ).sort_values('name')

    def to_dataframe_peaks(self):
        regex = re.compile(r'p([0-9]+)_(.*)')
        ret = defaultdict(dict)
        for group_i, group in enumerate(self):
            for par in group.params:
                m = regex.match(par)
                if m is None:
                    continue
                peak_i, par_name = m.groups()
                ret[f'g{group_i:02d}_p{peak_i}'][par_name] = group.params[par].value
                ret[f'g{group_i:02d}_p{peak_i}'][f'{par_name}_stderr'] = group.params[par].stderr
        return pd.DataFrame.from_dict(ret, orient='index')

    def to_csv(self, path_or_buf=None, sep=',', **kwargs):
        return self.to_dataframe_peaks().to_csv(path_or_buf=path_or_buf, sep=sep, **kwargs)

    def gen_fake_spectrum(self, xarr):
        summ = np.zeros_like(xarr)
        last_i = 0
        last_y = 0
        for m in self:
            if is_unfitted_group(m):
                continue
            mx = m.userkws['x']
            xi = np.searchsorted(xarr, mx)
            evalm = m.eval()
            summ[xi] = evalm
            summ[np.arange(last_i, xi[0])] = np.interp(np.arange(last_i, xi[0]), [last_i, xi[0]], [last_y, evalm[0]])
            last_i = xi[-1]
            last_y = evalm[-1]
        fake_spe = Spectrum(x=xarr, y=summ)
        return fake_spe
