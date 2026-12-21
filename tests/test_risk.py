"""Проверки рисков на известных выборках без случайной ошибки."""

from typing import Any

import numpy as np
import pytest

from threatstats import (
    expected_loss,
    exceedance_probability,
    mean_confidence_interval,
    proportion_confidence_interval,
    simulate,
    BernoulliThreat,
    ConstantLoss,
    SimulationResult,
)


def test_expected_loss_and_interval() -> None:
    values = [0, 0, 10, 30]
    result = expected_loss(values)
    assert result.estimate == 10
    assert result == mean_confidence_interval(values)
    assert result.lower < result.estimate < result.upper


@pytest.mark.parametrize("threshold,k", [(0, 3), (10, 1), (20, 0), (100, 0)])
def test_strict_exceedance(threshold: float, k: int) -> None:
    result = exceedance_probability([0, 10, 10, 20], threshold)
    reference = proportion_confidence_interval(k, 4)
    assert result.threshold == threshold
    assert result.estimate == k / 4
    assert result.successes == k and result.n == 4
    assert result.lower == reference.lower
    assert result.upper == reference.upper
    assert result.method == "wilson"


def test_all_and_single_exceedance() -> None:
    assert exceedance_probability([2], 1).upper == 1
    assert exceedance_probability([0], 0).lower == 0
    assert expected_loss([0, 0]).upper == 0


@pytest.mark.parametrize(
    "data", [[], [-1, 2], [np.nan, 1], [np.inf, 1], [1, True], [[1, 2]]]
)
def test_invalid_loss_samples(data: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        expected_loss(data)
    with pytest.raises((TypeError, ValueError)):
        exceedance_probability(data, 0)


@pytest.mark.parametrize("threshold", [-1, np.nan, np.inf, True, "0"])
def test_invalid_threshold(threshold: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        exceedance_probability([0, 1], threshold)


def test_result_container_does_not_bypass_validation() -> None:
    original = simulate(BernoulliThreat(1, ConstantLoss(10), "RUB", "year"), 2)
    assert expected_loss(original).estimate == 10
    assert exceedance_probability(original, 5).estimate == 1
    tampered = SimulationResult(np.array([-1, 2]), original.metadata)
    with pytest.raises(ValueError):
        expected_loss(tampered)
