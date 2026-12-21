"""Графики ущерба без pyplot, GUI и изменения глобального стиля."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import t

from .data import LossSample, loss_data
from .simulation import SimulationResult
from .validation import (
    arithmetic,
    confidence_level,
    finite_result,
    integer,
    real_number,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

_BLUE = "#2563A6"
_TEAL = "#087F8C"
_FONT = "DejaVu Sans"


def _axes(ax: Axes | None) -> Axes:
    from matplotlib.axes import Axes
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if ax is not None:
        if not isinstance(ax, Axes):
            raise TypeError("ax: требуется matplotlib.axes.Axes")
        return ax
    fig = Figure(figsize=(9, 5), layout="constrained", facecolor="white")
    FigureCanvasAgg(fig)
    return fig.subplots()


def _style(ax: Axes, title: str, xlabel: str, ylabel: str) -> Figure:
    ax.set_title(title, fontsize=15, fontfamily=_FONT, color="#182B49", pad=16)
    ax.set_xlabel(xlabel, fontsize=11, fontfamily=_FONT, labelpad=10)
    ax.set_ylabel(ylabel, fontsize=11, fontfamily=_FONT, labelpad=10)
    ax.set_facecolor("white")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#AAB6C4")
    ax.grid(axis="y", alpha=0.6, color="#DCE3EB", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=10, labelfontfamily=_FONT)
    ax.xaxis.get_offset_text().set_fontfamily(_FONT)
    ax.yaxis.get_offset_text().set_fontfamily(_FONT)
    ax.legend(frameon=False, prop={"family": _FONT, "size": 10})
    figure = ax.figure
    while figure.figure is not figure:
        figure = figure.figure
    return figure


def _label(data: LossSample) -> str:
    return f"Ущерб, {data.currency} за {data.period}"


def plot_distribution(
    data: ArrayLike | SimulationResult | LossSample,
    *,
    bins: int = 40,
    ax: Axes | None = None,
    currency: str | None = None,
    period: str | None = None,
) -> Figure:
    """Гистограмма ущерба: абсолютное число периодов, bins > 0.

    Возвращает Figure, использует переданный Axes без очистки. Для массивов
    нужны currency/period. Ошибки типов/значений — TypeError/ValueError.
    Окно не открывается; стиль и backend вызывающего кода не меняются.
    """
    values = loss_data(data, currency=currency, period=period)
    count = integer(bins, "bins", minimum=1)
    with arithmetic():
        heights, edges = np.histogram(values.losses, bins=count)
        if not np.isfinite(edges).all():
            raise ValueError("Границы гистограммы не представимы в float64")
    axis = _axes(ax)
    axis.stairs(
        heights,
        edges,
        fill=True,
        color=_BLUE,
        alpha=0.85,
        label=f"Выборка: n = {values.losses.size:,}",
    )
    return _style(
        axis, "Распределение ущерба", _label(values), "Число периодов"
    )


def plot_ecdf(
    data: ArrayLike | SimulationResult | LossSample,
    *,
    ax: Axes | None = None,
    currency: str | None = None,
    period: str | None = None,
) -> Figure:
    """Эмпирическая F(t)=P(L<=t), включая атом в нуле; контракт как у hist."""
    values = loss_data(data, currency=currency, period=period)
    knots, counts = np.unique(values.losses, return_counts=True)
    x = np.r_[0.0, knots]
    y = np.r_[0.0, np.cumsum(counts) / values.losses.size]
    axis = _axes(ax)
    axis.step(
        x,
        y,
        where="post",
        color=_BLUE,
        linewidth=2,
        label="Эмпирическая F(t) = P(L ≤ t)",
    )
    axis.set_ylim(0, 1.03)
    return _style(
        axis,
        "Эмпирическая функция распределения",
        _label(values),
        "Накопленная вероятность",
    )


def plot_exceedance(
    data: ArrayLike | SimulationResult | LossSample,
    *,
    ax: Axes | None = None,
    currency: str | None = None,
    period: str | None = None,
) -> Figure:
    """Эмпирическая кривая строгого P(L>t), t>=0; контракт как у hist.

    Значения на скачках используют строгое неравенство: равенство исключено.
    """
    values = loss_data(data, currency=currency, period=period)
    ordered = np.sort(values.losses)
    x = np.unique(np.r_[0.0, ordered])
    y = (
        ordered.size - np.searchsorted(ordered, x, side="right")
    ) / ordered.size
    axis = _axes(ax)
    axis.step(
        x,
        y,
        where="post",
        color=_TEAL,
        linewidth=2,
        label="Эмпирическая P(L > t)",
    )
    axis.set_ylim(0, 1.03)
    return _style(
        axis,
        "Вероятность превышения ущерба",
        f"Порог, {values.currency} за {values.period}",
        "Вероятность строгого превышения",
    )


def _points(n: int, points: ArrayLike | None) -> NDArray[np.int64]:
    if points is None:
        return np.linspace(1, n, min(n, 200), dtype=np.int64)
    raw = np.asarray(points, dtype=object)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError("points: требуется непустая 1D-последовательность")
    checked = [integer(x, "points", minimum=1) for x in raw]
    if any(x > n for x in checked) or any(
        a >= b for a, b in zip(checked, checked[1:])
    ):
        raise ValueError("points: нужны возрастающие уникальные индексы <= n")
    return np.array(checked, dtype=np.int64)


def _prefix(
    values: NDArray[np.float64],
    points: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    # Уэлфорд: O(n) времени, O(k) памяти, без разности больших квадратов.
    means, moments = np.empty(points.size), np.empty(points.size)
    average = moment = 0.0
    target = 0
    for n, value in enumerate(values, 1):
        delta = float(value) - average
        average += delta / n
        moment += delta * (float(value) - average)
        if n == points[target]:
            means[target] = finite_result(average)
            moments[target] = finite_result(moment)
            target += 1
            if target == points.size:
                break
    return means, moments


def plot_convergence(
    data: ArrayLike | SimulationResult | LossSample,
    *,
    confidence: float = 0.95,
    analytical: float | None = None,
    points: ArrayLike | None = None,
    ax: Axes | None = None,
    currency: str | None = None,
    period: str | None = None,
) -> Figure:
    """Накопленное среднее и приближённый интервал Стьюдента по выборке.

    points — возрастающие целые размеры префиксов (по умолчанию <=200).
    Для n=1 интервал не строится. analytical — опциональное E[L]>=0.
    Повторного моделирования нет; O(n) времени и O(k) накопленных оценок.
    Входы, единицы, Figure/Axes и ошибки — как у plot_distribution.
    """
    values = loss_data(data, currency=currency, period=period)
    level = confidence_level(confidence)
    reference = (
        None if analytical is None else real_number(analytical, "analytical")
    )
    if reference is not None and reference < 0:
        raise ValueError("analytical: требуется неотрицательное значение")
    indices = _points(values.losses.size, points)
    means, moments = _prefix(values.losses, indices)
    mask = indices >= 2
    with arithmetic():
        half = t.isf((1 - level) / 2, indices[mask] - 1) * (
            np.sqrt(moments[mask] / (indices[mask] - 1))
            / np.sqrt(indices[mask])
        )
        lower, upper = means[mask] - half, means[mask] + half
        if not np.isfinite(np.r_[lower, upper]).all():
            raise ValueError("Интервал не представим в float64")
    axis = _axes(ax)
    axis.plot(
        indices, means, color=_BLUE, linewidth=2, label="Накопленное среднее"
    )
    if mask.any():
        axis.fill_between(
            indices[mask],
            lower,
            upper,
            alpha=0.18,
            color=_BLUE,
            label=f"{level:.1%} интервал Стьюдента",
        )
    if reference is not None:
        axis.axhline(
            reference,
            color=_TEAL,
            linestyle="--",
            linewidth=1.8,
            label="Аналитическое E[L]",
        )
    return _style(
        axis,
        "Сходимость оценки среднего ущерба",
        "Число периодов",
        f"Средний ущерб, {values.currency} за {values.period}",
    )


def _require_figure(figure: Figure) -> Figure:
    from matplotlib.figure import Figure

    if not isinstance(figure, Figure):
        raise TypeError("figure: требуется matplotlib.figure.Figure")
    return figure
