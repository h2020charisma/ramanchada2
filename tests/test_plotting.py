import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.container import ErrorbarContainer  # noqa: E402

from ramanchada2.spectrum import Spectrum  # noqa: E402


@pytest.fixture
def spe():
    x = np.linspace(100, 200, 11)
    return Spectrum(x=x, y=np.sin(x / 10) + 2)


@pytest.fixture(autouse=True)
def close_figs():
    yield
    plt.close("all")


def _has_errorbar(ax):
    return any(isinstance(c, ErrorbarContainer) for c in ax.containers)


def test_no_errors_uses_plain_line_even_with_capsize(spe):
    with plt.rc_context({"errorbar.capsize": 5}):
        fig, ax = plt.subplots()
        spe.plot(ax=ax, label="a")
    assert not _has_errorbar(ax)
    assert len(ax.lines) == 1  # no caps / bar lines
    assert len(ax.collections) == 0
    assert ax.lines[0].get_marker() in ("None", None, "")


def test_zero_errors_uses_plain_line(spe):
    spe.x_err = np.zeros_like(spe.x)
    spe.y_err = np.zeros_like(spe.y)
    with plt.rc_context({"errorbar.capsize": 5}):
        fig, ax = plt.subplots()
        spe.plot(ax=ax, label="a")
    assert not _has_errorbar(ax)
    assert len(ax.lines) == 1


def test_errorbars_kept_when_errors_exist(spe):
    spe.y_err = np.full_like(spe.y, 0.1)
    fig, ax = plt.subplots()
    spe.plot(ax=ax, label="a")
    assert _has_errorbar(ax)

    spe2 = Spectrum(x=spe.x, y=spe.y)
    spe2.x_err = np.full_like(spe.x, 0.5)
    fig, ax2 = plt.subplots()
    spe2.plot(ax=ax2, label="a")
    assert _has_errorbar(ax2)


def test_caller_supplied_errors_use_errorbar(spe):
    fig, ax = plt.subplots()
    spe.plot(ax=ax, label="a", yerr=np.full_like(spe.y, 0.2))
    assert _has_errorbar(ax)


def test_fmt_honoured(spe):
    fig, ax = plt.subplots()
    spe.plot(ax=ax, label="a", fmt=":")
    assert not _has_errorbar(ax)
    assert ax.lines[0].get_linestyle() == ":"

    fig, ax = plt.subplots()
    spe.plot(ax=ax, label="a", fmt="o")
    assert ax.lines[0].get_marker() == "o"


def test_fmt_none_draws_no_data_line(spe):
    fig, ax = plt.subplots()
    spe.plot(ax=ax, label="a", fmt="none")
    assert len(ax.lines) == 0


def test_errorbar_only_kwargs_dropped(spe):
    fig, ax = plt.subplots()
    spe.plot(ax=ax, label="a", ecolor="r", elinewidth=2, capsize=3, capthick=1,
             barsabove=True, lolims=False, uplims=False, xlolims=False, xuplims=False,
             errorevery=1, color="green")
    assert not _has_errorbar(ax)
    assert ax.lines[0].get_color() == "green"


def test_no_legend_when_unlabelled(spe):
    fig, ax = plt.subplots()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        spe.plot(ax=ax)  # default label ' '
    assert ax.get_legend() is None
    assert not any("No artists with labels" in str(w.message) for w in rec)


def test_legend_when_labelled(spe):
    fig, ax = plt.subplots()
    spe.plot(ax=ax, label="spectrum")
    leg = ax.get_legend()
    assert leg is not None
    assert [t.get_text() for t in leg.get_texts()] == ["spectrum"]


def test_legend_when_labelled_with_errors(spe):
    spe.y_err = np.full_like(spe.y, 0.1)
    fig, ax = plt.subplots()
    spe.plot(ax=ax, label="spectrum")
    assert ax.get_legend() is not None
