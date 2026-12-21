"""Проверки данных графиков с Agg, без сравнения пикселей разных ОС."""

from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure
import numpy as np
import pytest

from threatstats import (
    LossSample,
    BernoulliThreat,
    ConstantLoss,
    simulate,
    plot_distribution,
    plot_ecdf,
    plot_exceedance,
    plot_convergence,
)

PLOTS = (plot_distribution, plot_ecdf, plot_exceedance, plot_convergence)


def values() -> LossSample:
    return LossSample(np.array([0.0, 1.0, 2.0, 2.0]), "руб.", "год")


@pytest.mark.parametrize("plot", PLOTS)
def test_figures_axes_style_and_cyrillic(plot: Any) -> None:
    before = matplotlib.rcParams.copy()
    fig = plot(values())
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 1
    axis = fig.axes[0]
    assert "руб." in (axis.get_xlabel() + axis.get_ylabel())
    assert "год" in (axis.get_xlabel() + axis.get_ylabel())
    assert axis.get_title()
    assert axis.get_legend() is not None
    fig.canvas.draw()  # Включая отсутствие предупреждений о глифах кириллицы.
    assert dict(matplotlib.rcParams) == dict(before)
    supplied = Figure().subplots()
    supplied.plot([1, 2], [3, 4], label="Исходная линия")
    assert plot(values(), ax=supplied) is supplied.figure
    assert supplied.lines[0].get_label() == "Исходная линия"


def test_histogram_counts() -> None:
    fig = plot_distribution(values(), bins=2)
    data = fig.axes[0].patches[0].get_data()
    np.testing.assert_array_equal(data.values, [1, 3])
    np.testing.assert_array_equal(data.edges, [0, 1, 2])


def test_ecdf_and_strict_survival_at_atoms() -> None:
    f = plot_ecdf(values()).axes[0].lines[0]
    np.testing.assert_array_equal(f.get_xdata(), [0, 0, 1, 2])
    np.testing.assert_array_equal(f.get_ydata(), [0, 0.25, 0.5, 1])
    s = plot_exceedance(values()).axes[0].lines[0]
    np.testing.assert_array_equal(s.get_xdata(), [0, 1, 2])
    np.testing.assert_array_equal(s.get_ydata(), [0.75, 0.5, 0])
    assert s.get_drawstyle() == "steps-post"


def test_prefix_mean_student_band_and_reference() -> None:
    fig = plot_convergence(
        [1, 3, 5],
        currency="RUB",
        period="year",
        confidence=0.5,
        points=[1, 2, 3],
        analytical=3,
    )
    axis = fig.axes[0]
    np.testing.assert_array_equal(axis.lines[0].get_xdata(), [1, 2, 3])
    np.testing.assert_allclose(axis.lines[0].get_ydata(), [1, 2, 3])
    np.testing.assert_array_equal(axis.lines[1].get_ydata(), [3, 3])
    # При j=2: mean=2, SE=1, t(.75,1)=1 (Коши), границы [1,3].
    vertices = axis.collections[0].get_paths()[0].vertices
    at_two = vertices[vertices[:, 0] == 2, 1]
    assert min(at_two) == pytest.approx(1, abs=1e-10)
    assert max(at_two) == pytest.approx(3, abs=1e-10)


def test_stable_prefix_on_large_offset_and_custom_last_point() -> None:
    fig = plot_convergence(
        [1e12, 1e12 + 2, 1e12 + 4, 1e12 + 6],
        currency="RUB",
        period="year",
        points=[2, 3],
    )
    np.testing.assert_allclose(
        fig.axes[0].lines[0].get_ydata(), [1e12 + 1, 1e12 + 2]
    )


@pytest.mark.parametrize("plot", PLOTS)
@pytest.mark.parametrize("data", [[0], [2, 2, 2]])
def test_constant_and_singleton(plot: Any, data: Any) -> None:
    fig = plot(data, currency="RUB", period="year")
    fig.canvas.draw()
    if plot is plot_convergence and len(data) == 1:
        assert len(fig.axes[0].collections) == 0


def test_default_checkpoint_count_and_no_rng_changes() -> None:
    before = np.random.get_state()
    result = simulate(
        BernoulliThreat(1, ConstantLoss(5), "RUB", "year"), 1000, seed=1
    )
    fig = plot_convergence(result)
    points = fig.axes[0].lines[0].get_xdata()
    assert len(points) == 200 and points[0] == 1 and points[-1] == 1000
    np.testing.assert_array_equal(fig.axes[0].lines[0].get_ydata(), 5)
    after = np.random.get_state()
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


@pytest.mark.parametrize("plot", PLOTS)
@pytest.mark.parametrize("data", [[], [-1, 2], [np.nan], [np.inf], [True, 1]])
def test_invalid_data(plot: Any, data: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        plot(data, currency="RUB", period="year")


@pytest.mark.parametrize("plot", PLOTS)
def test_invalid_axes_and_units(plot: Any) -> None:
    with pytest.raises(TypeError):
        plot(values(), ax="axes")
    with pytest.raises(TypeError):
        plot([1, 2])
    with pytest.raises(ValueError):
        plot(values(), currency="USD")
    with pytest.raises(ValueError):
        plot(LossSample(np.array([1]), "", "year"))


@pytest.mark.parametrize(
    "points", [[], [[1]], [0], [5], [2, 1], [1, 1], [True], [1.0]]
)
def test_invalid_checkpoints(points: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        plot_convergence(values(), points=points)


@pytest.mark.parametrize("analytical", [-1, np.inf, True])
def test_invalid_reference(analytical: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        plot_convergence(values(), analytical=analytical)


@pytest.mark.parametrize("bins", [0, True, 1.5])
def test_invalid_bins(bins: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        plot_distribution(values(), bins=bins)


def test_prefix_overflow() -> None:
    with pytest.raises(ValueError, match="float64"):
        plot_convergence([0, 1e308], currency="RUB", period="year")


@pytest.mark.parametrize("plot", PLOTS)
def test_supplied_subfigure_returns_root_figure(plot: Any) -> None:
    root = Figure()
    axis = root.subfigures(1, 1).subplots()
    assert plot(values(), ax=axis) is root
