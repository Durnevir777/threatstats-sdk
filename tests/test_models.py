"""Контракты параметров и аналитические эталоны моделей."""

from dataclasses import FrozenInstanceError
from math import exp, log
from typing import Any

import numpy as np
import pytest

from threatstats import (
    BernoulliThreat,
    PoissonThreat,
    ConstantLoss,
    UniformLoss,
    LognormalLoss,
    analytical_expected_loss,
)


def threat(loss: Any, **kwargs: Any) -> BernoulliThreat:
    return BernoulliThreat(0.25, loss, currency="RUB", period="year", **kwargs)


@pytest.mark.parametrize(
    "model,expected",
    [
        (threat(ConstantLoss(100)), 25),
        (threat(UniformLoss(10, 30)), 5),
        (threat(LognormalLoss(log(10), 1)), 2.5 * exp(0.5)),
        (PoissonThreat(2, ConstantLoss(100), "RUB", "year"), 200),
        (PoissonThreat(3, UniformLoss(10, 30), "RUB", "year"), 60),
    ],
)
def test_analytical_mean(model: Any, expected: float) -> None:
    assert analytical_expected_loss(model) == pytest.approx(expected)


def test_joint_expectation_and_boundary_parameters() -> None:
    a = BernoulliThreat(1, ConstantLoss(10), "RUB", "year")
    b = PoissonThreat(0, LognormalLoss(1000, 1), "RUB", "year")
    assert analytical_expected_loss((a, b)) == 10
    assert analytical_expected_loss(threat(ConstantLoss(0))) == 0
    assert analytical_expected_loss(
        threat(UniformLoss(1e308, 1.6e308))
    ) == pytest.approx(0.25 * 1.3e308)
    with pytest.raises(FrozenInstanceError):
        a.probability = 0
    assert ConstantLoss(np.int64(1)).amount == 1.0


@pytest.mark.parametrize("bad", [True, np.bool_(True), "1", None, 1j])
@pytest.mark.parametrize(
    "kind", ["constant", "low", "high", "mu", "sigma", "p", "rate"]
)
def test_parameter_types(kind: str, bad: Any) -> None:
    with pytest.raises(TypeError):
        make_invalid(kind, bad)


def make_invalid(kind: str, value: Any) -> Any:
    factories = {
        "constant": lambda: ConstantLoss(value),
        "low": lambda: UniformLoss(value, 10),
        "high": lambda: UniformLoss(0, value),
        "mu": lambda: LognormalLoss(value, 1),
        "sigma": lambda: LognormalLoss(0, value),
        "p": lambda: BernoulliThreat(value, ConstantLoss(1), "RUB", "year"),
        "rate": lambda: PoissonThreat(value, ConstantLoss(1), "RUB", "year"),
    }
    return factories[kind]()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize(
    "kind", ["constant", "low", "high", "mu", "sigma", "p", "rate"]
)
def test_parameter_finiteness(kind: str, bad: float) -> None:
    with pytest.raises(ValueError):
        make_invalid(kind, bad)


@pytest.mark.parametrize(
    "kind,value",
    [
        ("constant", -1),
        ("low", -1),
        ("high", 0),
        ("sigma", 0),
        ("sigma", -1),
        ("p", -0.1),
        ("p", 1.1),
        ("rate", -1),
    ],
)
def test_parameter_ranges(kind: str, value: float) -> None:
    with pytest.raises(ValueError):
        make_invalid(kind, value)


@pytest.mark.parametrize("loss", [None, 10, "uniform"])
def test_loss_model_type(loss: Any) -> None:
    with pytest.raises(TypeError):
        threat(loss)


@pytest.mark.parametrize("name", ["currency", "period"])
@pytest.mark.parametrize("value", [None, 1, "", "  "])
def test_units(name: str, value: Any) -> None:
    args = dict(
        probability=0.5, loss=ConstantLoss(1), currency="RUB", period="year"
    )
    args[name] = value
    with pytest.raises(
        TypeError if not isinstance(value, str) else ValueError
    ):
        BernoulliThreat(**args)


@pytest.mark.parametrize(
    "loss",
    [LognormalLoss(1000, 1), LognormalLoss(0, 1e308), LognormalLoss(-1000, 1)],
)
def test_analytical_float64_limits(loss: Any) -> None:
    with pytest.raises(ValueError):
        analytical_expected_loss(threat(loss))


def test_expected_loss_product_and_sum_overflow() -> None:
    with pytest.raises(ValueError):
        analytical_expected_loss(
            PoissonThreat(10, ConstantLoss(1e308), "RUB", "year")
        )
    big = BernoulliThreat(1, ConstantLoss(1e308), "RUB", "year")
    with pytest.raises(ValueError):
        analytical_expected_loss([big, big])
