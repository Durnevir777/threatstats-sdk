"""Границы контрактов и реальные ошибки входов/арифметики."""

import warnings

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from threatstats import (
    describe,
    maximum,
    mean,
    mean_confidence_interval,
    median,
    minimum,
    proportion_confidence_interval,
    quantile,
    standard_deviation,
    variance,
)

SAMPLE_FUNCTIONS = (
    mean, median, minimum, maximum, variance, standard_deviation,
    describe, mean_confidence_interval,
)


@pytest.mark.parametrize("function", SAMPLE_FUNCTIONS)
@pytest.mark.parametrize("data", [[], [[1, 2]], np.array(1), [[1], [2, 3]]])
def test_invalid_shape_and_empty(
    function: Callable[..., Any], data: Any
) -> None:
    with pytest.raises(ValueError):
        function(data)


@pytest.mark.parametrize("function", SAMPLE_FUNCTIONS)
@pytest.mark.parametrize(
    "data",
    [[1, True], [np.bool_(False), 2], [1, '2'], [1, 2j], [1, None],
     np.array([True, False]), np.array(['1', '2']),
     np.ma.array([1, 2], mask=[False, True]), '12', b'12'],
)
def test_invalid_sample_element_types(
    function: Callable[..., Any], data: Any
) -> None:
    with pytest.raises(TypeError):
        function(data)


@pytest.mark.parametrize("function", SAMPLE_FUNCTIONS)
@pytest.mark.parametrize("bad", [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_sample(function: Callable[..., Any], bad: float) -> None:
    with pytest.raises(ValueError):
        function([1, bad])


@pytest.mark.parametrize(
    "function",
    [variance, standard_deviation, describe, mean_confidence_interval],
)
def test_too_few_observations(function: Callable[..., Any]) -> None:
    with pytest.raises(ValueError):
        function([1])


@pytest.mark.parametrize("function", [variance, standard_deviation, describe])
@pytest.mark.parametrize("bad", [True, np.bool_(False), 1.0, '1', None])
def test_ddof_type(function: Callable[..., Any], bad: Any) -> None:
    with pytest.raises(TypeError):
        function([1, 2], ddof=bad)


@pytest.mark.parametrize("function", [variance, standard_deviation, describe])
@pytest.mark.parametrize("bad", [-1, 2, 100])
def test_ddof_value(function: Callable[..., Any], bad: int) -> None:
    with pytest.raises(ValueError):
        function([1, 2], ddof=bad)


@pytest.mark.parametrize("bad", [True, np.bool_(False), '0.5', None, 1j])
def test_quantile_level_type(bad: Any) -> None:
    with pytest.raises(TypeError):
        quantile([1, 2], bad)
    with pytest.raises(TypeError):
        describe([1, 2], quantiles=[bad])


@pytest.mark.parametrize(
    "bad", [-0.1, 1.1, float("nan"), float("inf"), -float("inf"), 10**400]
)
def test_quantile_level_value(bad: Any) -> None:
    with pytest.raises(ValueError):
        quantile([1, 2], bad)
    with pytest.raises(ValueError):
        describe([1, 2], quantiles=[bad])


@pytest.mark.parametrize("levels", [0.5, [[0.5]]])
def test_quantile_levels_shape(levels: Any) -> None:
    with pytest.raises(ValueError):
        describe([1, 2], quantiles=levels)


@pytest.mark.parametrize("bad", [True, np.bool_(False), '0.95', None, 1j])
def test_confidence_type(bad: Any) -> None:
    with pytest.raises(TypeError):
        mean_confidence_interval([1, 2], confidence=bad)
    with pytest.raises(TypeError):
        proportion_confidence_interval(1, 2, confidence=bad)


@pytest.mark.parametrize(
    "bad",
    [0, 1, -0.1, 1.1, float("nan"), float("inf"), -float("inf"), 10**400],
)
def test_confidence_value(bad: Any) -> None:
    with pytest.raises(ValueError):
        mean_confidence_interval([1, 2], confidence=bad)
    with pytest.raises(ValueError):
        proportion_confidence_interval(1, 2, confidence=bad)


@pytest.mark.parametrize("bad", [True, np.bool_(False), 1.0, '1', None, 1j])
def test_count_type(bad: Any) -> None:
    with pytest.raises(TypeError):
        proportion_confidence_interval(bad, 2)
    with pytest.raises(TypeError):
        proportion_confidence_interval(1, bad)


@pytest.mark.parametrize(
    "k,n", [(-1, 2), (3, 2), (0, 0), (0, -1), (0, 10**400)]
)
def test_count_value(k: int, n: int) -> None:
    with pytest.raises(ValueError):
        proportion_confidence_interval(k, n)


def test_unrepresentable_input_integer() -> None:
    with pytest.raises(ValueError, match='float64'):
        mean([10**400])


@pytest.mark.parametrize(
    "function,data",
    [(mean, [1e308, 1e308]), (variance, [-1e200, 1e200]),
     (standard_deviation, [-1e200, 1e200]), (describe, [-1e200, 1e200]),
     (median, [-1e308, 1e308]),
     (mean_confidence_interval, [-1e200, 1e200])],
)
def test_arithmetic_overflow_is_value_error_without_warning(
    function: Callable[..., Any], data: Any
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(ValueError, match='float64'):
            function(data)


def test_large_interval_with_representable_variance_is_finite() -> None:
    # Большой t при n=2 увеличивает интервал, но не переполняет float64.
    result = mean_confidence_interval(
        [-1e150, 1e150], confidence=np.nextafter(1., 0.)
    )
    assert np.isfinite([result.lower, result.upper]).all()
    assert result.upper > 1e160
    assert result.lower == -result.upper


@pytest.mark.parametrize(
    "data", [None, {}, iter([1, 2]), True, np.bool_(False)]
)
def test_unsupported_container(data: Any) -> None:
    with pytest.raises(TypeError):
        mean(data)


def test_numpy_error_policy_is_restored() -> None:
    previous = np.geterr()
    with pytest.raises(ValueError):
        mean([1e308, 1e308])
    assert np.geterr() == previous
