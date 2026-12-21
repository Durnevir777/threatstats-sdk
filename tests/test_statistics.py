"""Детерминированные эталоны, не использующие формулы из SDK или SciPy."""

from dataclasses import FrozenInstanceError
from math import sqrt
from statistics import NormalDist

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from threatstats import (
    ConfidenceInterval,
    DescriptiveStatistics,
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


def test_describe_hand_calculated_sample() -> None:
    """[1,2,4,5]: сумма 12, сумма квадратов отклонений 10."""
    result = describe([5, 1, 4, 2])
    assert isinstance(result, DescriptiveStatistics)
    assert result.n == 4
    assert result.mean == result.median == 3.0
    assert result.minimum == 1.0
    assert result.maximum == 5.0
    assert result.variance == pytest.approx(10 / 3)
    assert result.standard_deviation == pytest.approx(sqrt(10 / 3))
    assert result.ddof == 1
    assert result.quantile_method == "linear"
    assert result.quantiles == ((0.25, 1.75), (0.5, 3.0), (0.75, 4.25))
    with pytest.raises(FrozenInstanceError):
        result.n = 0


@pytest.mark.parametrize(
    ("function", "expected"),
    [
        (mean, 3.0), (median, 3.0), (minimum, 1.0), (maximum, 5.0),
        (variance, 10 / 3), (standard_deviation, sqrt(10 / 3)),
    ],
)
def test_individual_statistics(
    function: Callable[..., Any], expected: float
) -> None:
    assert function((5, 1, 4, 2)) == pytest.approx(expected)


def test_population_variance_and_singleton() -> None:
    assert variance([1, 2, 4, 5], ddof=0) == 2.5
    expected = sqrt(2.5)
    assert standard_deviation([1, 2, 4, 5], ddof=0) == pytest.approx(expected)
    result = describe([-7], ddof=0, quantiles=())
    assert (
        result.mean == result.median == result.minimum == result.maximum == -7
    )
    assert result.variance == result.standard_deviation == 0.0
    assert result.quantiles == ()
    assert result.n == 1


@pytest.mark.parametrize("function", [mean, median, minimum, maximum])
def test_single_observation(function: Callable[..., Any]) -> None:
    assert function([2.5]) == 2.5


@pytest.mark.parametrize("q,expected", [(0, -2), (0.25, -1), (0.5, 0), (1, 2)])
def test_linear_quantiles(q: float, expected: float) -> None:
    assert quantile([2, -2, 0], q) == expected


def test_custom_quantiles_preserve_order_and_repetitions() -> None:
    result = describe([0, 10], quantiles=[1, 0.2, 0.2, 0])
    assert result.quantiles == (
        (1.0, 10.0), (0.2, 2.0), (0.2, 2.0), (0.0, 0.0)
    )
    assert quantile([42], 0.37) == 42


def test_constant_sample_and_interval() -> None:
    result = describe([7, 7, 7])
    assert result.variance == result.standard_deviation == 0.0
    interval = mean_confidence_interval([7, 7, 7])
    assert interval.estimate == interval.lower == interval.upper == 7.0


def test_student_interval_cauchy_exact_quantile() -> None:
    """При df=1 распределение Коши, t(0.75)=tan(pi/4)=1, SE=1."""
    result = mean_confidence_interval([1, 3], confidence=0.5)
    assert isinstance(result, ConfidenceInterval)
    assert result.estimate == 2.0
    assert result.lower == pytest.approx(1.0, abs=1e-10)
    assert result.upper == pytest.approx(3.0, abs=1e-10)
    assert result.confidence == 0.5
    assert result.method == "student_t"
    assert result.n == 2
    assert result.successes is None
    with pytest.raises(FrozenInstanceError):
        result.lower = 0


def test_student_interval_tabulated_reference() -> None:
    """Табличный t(0.975,4)=2.7764451051977987, x̄=3, SE=1/sqrt(2)."""
    result = mean_confidence_interval([1, 2, 3, 4, 5])
    half_width = 2.7764451051977987 / sqrt(2)
    assert result.lower == pytest.approx(3 - half_width, rel=1e-11)
    assert result.upper == pytest.approx(3 + half_width, rel=1e-11)
    assert result.confidence == 0.95


def test_student_interval_does_not_clip_negative_lower_bound() -> None:
    assert mean_confidence_interval([0, 1]).lower < 0


@pytest.mark.parametrize("k,n", [(0, 1), (1, 1), (0, 10), (10, 10), (3, 10)])
def test_wilson_against_score_equation_roots(k: int, n: int) -> None:
    """Независимый эталон: корни (k-np)^2 = z²*n*p*(1-p)."""
    result = proportion_confidence_interval(k, n)
    z = NormalDist().inv_cdf(0.975)
    # Квадратное уравнение A*p² + B*p + C = 0.
    a = n * n + z * z * n
    b = -(2 * k * n + z * z * n)
    c = k * k
    discriminant = b * b - 4 * a * c
    expected_lower = (-b - sqrt(discriminant)) / (2 * a)
    expected_upper = (-b + sqrt(discriminant)) / (2 * a)
    assert result.lower == pytest.approx(expected_lower, abs=2e-15)
    assert result.upper == pytest.approx(expected_upper, abs=2e-15)
    assert result.estimate == k / n
    assert result.n == n
    assert result.successes == k
    assert result.method == "wilson"
    assert 0 <= result.lower < result.upper <= 1


def test_wilson_known_z_one() -> None:
    """c = 2*Phi(1)-1: z=1; k=1,n=2 даёт (1±1/sqrt(3))/2."""
    confidence = 2 * NormalDist().cdf(1) - 1
    result = proportion_confidence_interval(1, 2, confidence=confidence)
    assert result.lower == pytest.approx((1 - 1 / sqrt(3)) / 2)
    assert result.upper == pytest.approx((1 + 1 / sqrt(3)) / 2)


def test_numpy_inputs_are_supported_and_unchanged() -> None:
    values = np.array([9, -1, 3, 5], dtype=np.float32)
    original = values.copy()
    values.flags.writeable = False
    result = describe(values, ddof=np.int64(0), quantiles=np.array([0, 1]))
    assert result.mean == 4
    assert result.variance == 13
    mean_confidence_interval(values, confidence=np.float64(0.9))
    np.testing.assert_array_equal(values, original)
    interval = proportion_confidence_interval(np.int32(2), np.int64(3))
    assert interval.successes == 2
    assert mean(np.array([1, 2], dtype=object)) == 1.5


def test_python_list_is_unchanged() -> None:
    values = [3, 1, 2]
    levels = [1, 0]
    describe(values, quantiles=levels)
    assert values == [3, 1, 2]
    assert levels == [1, 0]


def test_confidence_close_to_one_remains_finite() -> None:
    level = np.nextafter(1.0, 0.0)
    student = mean_confidence_interval([1, 2, 3], confidence=level)
    wilson = proportion_confidence_interval(1, 3, confidence=level)
    assert np.isfinite([student.lower, student.upper]).all()
    assert 0 <= wilson.lower < wilson.upper <= 1


def test_very_large_trial_count_without_integer_square_overflow() -> None:
    result = proportion_confidence_interval(10**199, 10**200)
    assert result.estimate == 0.1
    assert np.isfinite([result.lower, result.upper]).all()


def test_wilson_rare_success_without_intermediate_underflow() -> None:
    """При z=1, k=1 и огромном n границы асимптотически (3±sqrt(5))/(2n)."""
    n = 10**200
    confidence = 2 * NormalDist().cdf(1) - 1
    result = proportion_confidence_interval(1, n, confidence=confidence)
    assert result.lower * n == pytest.approx((3 - sqrt(5)) / 2)
    assert result.upper * n == pytest.approx((3 + sqrt(5)) / 2)
    assert result.lower <= result.estimate <= result.upper
