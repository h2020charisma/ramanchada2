from __future__ import annotations
from abc import ABC, abstractmethod
from matplotlib.axes import Axes

from .plot_style import style_of, subplots


def legend_if_labelled(ax, **kwargs):
    """Call ax.legend() only if some artist has a non-blank label; return the legend or None."""
    _, labels = ax.get_legend_handles_labels()
    if any(str(label).strip() for label in labels):
        return ax.legend(**kwargs)
    return None


class Plottable(ABC):
    def plot(self, ax=None, label=' ', **kwargs) -> Axes:
        """Plot into ``ax``; without it into a new figure in the ramanchada2 style."""
        with style_of(ax):
            if ax is None:
                fig, ax = subplots()
            self._plot(ax, label=label, **kwargs)
            legend_if_labelled(ax)
        return ax

    @abstractmethod
    def _plot(self, ax, **kwargs):
        pass
