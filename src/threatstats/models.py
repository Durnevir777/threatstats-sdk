"""Неизменяемые параметры независимых событий и тяжести ущерба."""

from collections.abc import Sequence
from dataclasses import dataclass

from .validation import real_number


def _nonnegative(value: float, name: str) -> float:
    result = real_number(value, name)
    if result < 0:
        raise ValueError(f"{name}: требуется неотрицательное значение")
    return result


@dataclass(frozen=True)
class ConstantLoss:
    """Постоянный ущерб amount >= 0 в единицах валюты сценария."""

    amount: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "amount", _nonnegative(self.amount, "amount"))


@dataclass(frozen=True)
class UniformLoss:
    """Равномерный ущерб на [low, high), 0 <= low < high."""

    low: float
    high: float

    def __post_init__(self) -> None:
        low = _nonnegative(self.low, "low")
        high = real_number(self.high, "high")
        if high <= low:
            raise ValueError("high: требуется low < high")
        object.__setattr__(self, "low", low)
        object.__setattr__(self, "high", high)


@dataclass(frozen=True)
class LognormalLoss:
    """ln(X) ~ Normal(mu, sigma²), sigma > 0; параметры логарифма ущерба."""

    mu: float
    sigma: float

    def __post_init__(self) -> None:
        mu = real_number(self.mu, "mu")
        sigma = real_number(self.sigma, "sigma")
        if sigma <= 0:
            raise ValueError("sigma: требуется sigma > 0")
        object.__setattr__(self, "mu", mu)
        object.__setattr__(self, "sigma", sigma)


type LossModel = ConstantLoss | UniformLoss | LognormalLoss


def _context(loss: LossModel, currency: str, period: str) -> None:
    if not isinstance(loss, (ConstantLoss, UniformLoss, LognormalLoss)):
        raise TypeError("loss: требуется поддерживаемая модель ущерба")
    for value, name in ((currency, "currency"), (period, "period")):
        if not isinstance(value, str):
            raise TypeError(f"{name}: требуется строка")
        if not value.strip():
            raise ValueError(f"{name}: пустая строка недопустима")


@dataclass(frozen=True)
class BernoulliThreat:
    """Не более одного события за period, вероятность probability в [0,1].

    Величина loss независима от события; currency и period заданы явно.
    Неверные типы дают TypeError, диапазоны/NaN/Inf — ValueError.
    """

    probability: float
    loss: LossModel
    currency: str
    period: str

    def __post_init__(self) -> None:
        p = real_number(self.probability, "probability")
        if not 0 <= p <= 1:
            raise ValueError("probability: требуется 0 <= probability <= 1")
        _context(self.loss, self.currency, self.period)
        object.__setattr__(self, "probability", p)


@dataclass(frozen=True)
class PoissonThreat:
    """Poisson(rate) событий за period, rate >= 0; тяжести iid.

    rate — число событий за весь period, не вероятность. События и тяжести
    независимы. Типы/диапазоны проверяются как у BernoulliThreat.
    """

    rate: float
    loss: LossModel
    currency: str
    period: str

    def __post_init__(self) -> None:
        rate = _nonnegative(self.rate, "rate")
        _context(self.loss, self.currency, self.period)
        object.__setattr__(self, "rate", rate)


type ThreatModel = BernoulliThreat | PoissonThreat


def scenarios(
    model: ThreatModel | Sequence[ThreatModel],
) -> tuple[ThreatModel, ...]:
    """Проверить набор независимых сценариев с общей валютой и периодом."""
    if isinstance(model, (BernoulliThreat, PoissonThreat)):
        result = (model,)
    elif isinstance(model, Sequence) and not isinstance(model, (str, bytes)):
        result = tuple(model)
    else:
        raise TypeError("model: требуется сценарий или последовательность")
    if not result:
        raise ValueError("model: требуется хотя бы один сценарий")
    if not all(
        isinstance(x, (BernoulliThreat, PoissonThreat)) for x in result
    ):
        raise TypeError("model: неподдерживаемый сценарий")
    if any(
        (x.currency, x.period) != (result[0].currency, result[0].period)
        for x in result
    ):
        raise ValueError("Сценарии должны иметь одинаковые currency и period")
    return result
