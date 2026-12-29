import logging

import matplotlib
import numpy as np
import pytest

import ramanchada2 as rc2
from ramanchada2.misc.types.fit_peaks_result import (FitPeaksResult,
                                                     is_unfitted_group)
from ramanchada2.misc.types.peak_candidates import ListPeakCandidateMultiModel

matplotlib.use('Agg')

LOGGER_NAME = 'ramanchada2.spectrum.peaks.fit_peaks'


@pytest.fixture(scope='module')
def spe():
    x = np.arange(0.0, 200.0, 0.5)
    y = np.exp(-0.5*((x-100)/4)**2) + np.exp(-0.5*((x-150)/4)**2)
    return rc2.spectrum.Spectrum(x=x, y=y)


def group_good(position=100):
    return dict(peaks=[dict(amplitude=1, position=position, sigma=4)],
                boundaries=(position-20, position+20))


# 5 samples in (29.5, 32.5) for 6 free parameters
GROUP_TINY = dict(peaks=[dict(amplitude=1e-3, position=30.5, sigma=0.5),
                         dict(amplitude=1e-3, position=31.5, sigma=0.5)],
                  boundaries=(29.5, 32.5))


def fit(spe, groups, **kwargs):
    cand = ListPeakCandidateMultiModel(root=groups)
    return spe.fit_peak_multimodel(profile='Gaussian', candidates=cand, **kwargs)


def test_issue_repro_does_not_raise(spe, caplog):
    res = fit(spe, [group_good(), GROUP_TINY])
    assert len(res.centers) == 1
    assert res.centers[0] == pytest.approx(100, abs=0.1)


@pytest.mark.parametrize('order', ['tiny_middle', 'tiny_last', 'tiny_first'])
def test_result_aligned_with_candidates(spe, order):
    good1, good2 = group_good(100), group_good(150)
    groups = dict(tiny_middle=[good1, GROUP_TINY, good2],
                  tiny_last=[good1, good2, GROUP_TINY],
                  tiny_first=[GROUP_TINY, good1, good2])[order]
    res = fit(spe, groups)
    assert len(res) == len(groups)
    unfitted = [is_unfitted_group(g) for g in res]
    assert unfitted == [g is GROUP_TINY for g in groups]
    np.testing.assert_allclose(res.centers, [100, 150], atol=0.1)
    # fitted groups sit at their candidate index
    for r, g in zip(res, groups):
        if g is not GROUP_TINY:
            assert r.params['p0_center'].value == pytest.approx(g['peaks'][0]['position'], abs=0.1)


def test_warning_is_logged(spe, caplog):
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        fit(spe, [group_good(), GROUP_TINY])
    records = [r for r in caplog.records if r.name == LOGGER_NAME and r.levelno == logging.WARNING]
    assert len(records) == 1
    msg = records[0].getMessage()
    assert '29.5' in msg and '32.5' in msg
    assert '5 samples' in msg
    assert '6 free parameters' in msg


def test_vary_baseline_counts_baseline_parameters(spe, caplog):
    # 1 Gaussian = 3 free parameters; with the baseline 5. The window has 4 samples.
    group = dict(peaks=[dict(amplitude=1e-3, position=30.5, sigma=0.5)], boundaries=(29.8, 31.8))
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        res = fit(spe, [group], vary_baseline=True)
    assert len(res) == 1 and is_unfitted_group(res[0])
    assert '5 free parameters' in caplog.text
    res = fit(spe, [group], vary_baseline=False)
    assert len(res) == 1 and not is_unfitted_group(res[0])


def test_unfitted_group_in_consumers(spe, tmp_path):
    groups = [group_good(100), GROUP_TINY, group_good(150)]
    cand = ListPeakCandidateMultiModel(root=groups)
    res = fit(spe, groups)
    assert res.centers.shape == (2,)
    assert res.fwhm.shape == (2,)
    assert res.amplitudes.shape == (2,)
    assert len(res.dumps()) == 3
    df = res.to_dataframe_peaks()
    assert list(df.index) == ['g00_p0', 'g02_p0']
    assert not res.to_dataframe().empty
    pos, amp = res.center_amplitude(threshold=1e6)
    assert len(pos) == 2
    bounds = res.boundaries()
    assert len(bounds) == 3 and np.isnan(bounds[1]).all()
    # plotting of the three variants must not fail
    for kw in (dict(), dict(peak_candidate_groups=cand), dict(peak_candidate_groups=cand, individual_peaks=True)):
        res.plot(**kw)
    # round trip through json keeps the placeholder and the alignment
    loaded = FitPeaksResult.loads(res.dumps())
    assert [is_unfitted_group(g) for g in loaded] == [False, True, False]
    np.testing.assert_allclose(loaded.centers, res.centers)


def test_all_groups_unfitted(spe):
    res = fit(spe, [GROUP_TINY])
    assert len(res) == 1
    assert res.centers.size == 0
    assert res.to_dataframe_peaks().empty
    assert res.to_dataframe().empty


def test_fit_peaks_filter_keeps_alignment(spe):
    groups = [group_good(100), GROUP_TINY, group_good(150)]
    cand = ListPeakCandidateMultiModel(root=groups)
    spe_c = spe.__class__(x=spe.x, y=spe.y)
    spe_c.result = cand.model_dump()
    spe_f = spe_c.fit_peaks_filter(profile='Gaussian')
    loaded = FitPeaksResult.loads(spe_f.result)
    assert [is_unfitted_group(g) for g in loaded] == [False, True, False]


def test_all_groups_fit_result_unchanged(spe):
    groups = [group_good(100), group_good(150)]
    res = fit(spe, groups)
    assert len(res) == 2
    assert not any(is_unfitted_group(g) for g in res)
    np.testing.assert_allclose(res.centers, [100, 150], atol=0.1)
    # the same as fitting every group on its own
    for g, r in zip(groups, res):
        single = fit(spe, [g])
        assert single[0].values == r.values
