"""Оценки риска из выборки и аналитическое ожидание базовых моделей."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from math import exp, fsum

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .data import LossSample
from .models import (
    BernoulliThreat,
    ConstantLoss,
    ThreatModel,
    UniformLoss,
    scenarios,
)
from .simulation import SimulationResult
from .statistics import (
    ConfidenceInterval,
    mean_confidence_interval,
    proportion_confidence_interval,
)
from .validation import arithmetic, finite_result, real_number, sample


@dataclass(frozen=True)
class ExceedanceProbability(ConfidenceInterval):
    """Вероятность L > threshold, число превышений successes и интервал.

    threshold — конечный неотрицательный ущерб в единицах выборки.
    Равенство threshold не считается превышением.
    """

    threshold: float = field(kw_only=True)


def _loss_sample(
    data: ArrayLike | SimulationResult | LossSample, min_size: int
) -> NDArray[np.float64]:
    values = sample(
        data.losses
        if isinstance(data, (SimulationResult, LossSample))
        else data,
        min_size=min_size,
    )
    if np.any(values < 0):
        raise ValueError("Ущерб должен быть неотрицательным")
    return values


def expected_loss(
    data: ArrayLike | SimulationResult | LossSample,
    *,
    confidence: float = 0.95,
) -> ConfidenceInterval:
    """Средний ущерб и интервал Стьюдента по неотрицательной выборке n >= 2.

    Единицы совпадают со входом. Интервал для ненормального ущерба приближён,
    нижняя граница не обрезается. Валидация и ошибки — как у статистики.
    """
    return mean_confidence_interval(
        _loss_sample(data, 2), confidence=confidence
    )


def exceedance_probability(
    data: ArrayLike | SimulationResult | LossSample,
    threshold: float,
    *,
    confidence: float = 0.95,
) -> ExceedanceProbability:
    """Оценить P(L > threshold) и интервал Уилсона, n >= 1.

    Ущерб и threshold >= 0, конечны; граница строго исключается.
    Испытания независимы; ошибки типов/значений — TypeError/ValueError.
    """
    limit = real_number(threshold, "threshold")
    if limit < 0:
        raise ValueError("threshold: требуется неотрицательное значение")
    values = _loss_sample(data, 1)
    k = int(np.count_nonzero(values > limit))
    interval = proportion_confidence_interval(
        k, values.size, confidence=confidence
    )
    return ExceedanceProbability(
        interval.estimate,
        interval.lower,
        interval.upper,
        interval.confidence,
        interval.method,
        interval.n,
        interval.successes,
        threshold=limit,
    )


def analytical_expected_loss(
    model: ThreatModel | Sequence[ThreatModel],
) -> float:
    """E[L] = p*E[X] или rate*E[X], для набора — сумма ожиданий.

    Единицы — общая currency за общий period. Величина ущерба независима
    от числа событий; сумма сценариев допускается только с общей единицей.
    Для LognormalLoss E[X]=exp(mu+sigma²/2). Переполнение даёт ValueError.
    """
    results: list[float] = []
    with arithmetic():
        for threat in scenarios(model):
            rate = (
                threat.probability
                if isinstance(threat, BernoulliThreat)
                else threat.rate
            )
            if rate == 0:
                results.append(0.0)
                continue
            loss = threat.loss
            if isinstance(loss, ConstantLoss):
                severity = loss.amount
            elif isinstance(loss, UniformLoss):
                severity = loss.low / 2 + loss.high / 2
            else:
                exponent = finite_result(loss.mu + loss.sigma**2 / 2)
                severity = finite_result(exp(exponent))
                if severity == 0:
                    raise ValueError("Ожидание ущерба округлилось до нуля")
            results.append(finite_result(rate * severity))
        return finite_result(fsum(results))
