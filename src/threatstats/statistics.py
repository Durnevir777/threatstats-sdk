"""Описательная статистика и интервалы для независимых наблюдений."""

from dataclasses import dataclass
from math import sqrt
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm, t

from .validation import (
    arithmetic,
    confidence_level,
    degrees_of_freedom,
    finite_result,
    integer,
    quantile_level,
    real_number,
    sample,
)


@dataclass(frozen=True)
class DescriptiveStatistics:
    """Сводка выборки; единицы совпадают со входом, у variance — их квадрат.

    n — размер, ddof — поправка дисперсии. quantiles содержит пары
    (уровень, значение) в заданном порядке, quantile_method — интерполяцию.
    """

    n: int
    mean: float
    median: float
    minimum: float
    maximum: float
    variance: float
    standard_deviation: float
    ddof: int
    quantiles: tuple[tuple[float, float], ...]
    quantile_method: Literal["linear"] = "linear"


@dataclass(frozen=True)
class ConfidenceInterval:
    """Оценка и границы двустороннего интервала с уровнем confidence.

    n — число наблюдений/испытаний. method: student_t или wilson.
    successes — число успехов для Уилсона, None для среднего.
    Единицы интервала среднего совпадают с входом; доля безразмерна.
    """

    estimate: float
    lower: float
    upper: float
    confidence: float
    method: Literal["student_t", "wilson"]
    n: int
    successes: int | None = None


def _mean(values: NDArray[np.float64]) -> float:
    with arithmetic():
        return finite_result(np.mean(values))


def _variance(values: NDArray[np.float64], ddof: int) -> float:
    with arithmetic():
        return finite_result(np.var(values, ddof=ddof))


def _quantiles(
    values: NDArray[np.float64], levels: NDArray[np.float64]
) -> tuple[float, ...]:
    with arithmetic():
        results = np.quantile(values, levels, method="linear")
        return tuple(finite_result(value) for value in results)


def mean(data: ArrayLike) -> float:
    """Среднее непустой 1D-выборки в её единицах, n >= 1.

    TypeError — невещественные элементы/bool; ValueError — форма, пустота,
    NaN/Inf или вычислительное переполнение. Вход не изменяется.
    """
    return _mean(sample(data))


def quantile(data: ArrayLike, q: float) -> float:
    """Квантиль непустой 1D-выборки, q в [0, 1], метод linear NumPy.

    Результат в единицах входа. Ошибки данных — как у mean;
    неверный тип q даёт TypeError, диапазон/NaN/Inf — ValueError.
    """
    values = sample(data)
    level = quantile_level(q)
    return _quantiles(values, np.array([level]))[0]


def median(data: ArrayLike) -> float:
    """Медиана непустой 1D-выборки в её единицах (квантиль 0.5).

    Валидация и ошибки — как у quantile; вход не изменяется.
    """
    return quantile(data, 0.5)


def minimum(data: ArrayLike) -> float:
    """Минимум непустой 1D-выборки в её единицах; ошибки — как у mean."""
    return float(np.min(sample(data)))


def maximum(data: ArrayLike) -> float:
    """Максимум непустой 1D-выборки в её единицах; ошибки — как у mean."""
    return float(np.max(sample(data)))


def variance(data: ArrayLike, *, ddof: int = 1) -> float:
    """Дисперсия с делителем n-ddof, ddof = 0 или 1, n > ddof.

    Единицы — квадрат входных. Валидация данных — как у mean;
    неверный тип ddof даёт TypeError, значение/длина — ValueError.
    """
    correction = degrees_of_freedom(ddof)
    return _variance(sample(data, min_size=correction + 1), correction)


def standard_deviation(data: ArrayLike, *, ddof: int = 1) -> float:
    """Корень дисперсии в единицах входа; контракт совпадает с variance."""
    return sqrt(variance(data, ddof=ddof))


def describe(
    data: ArrayLike,
    *,
    ddof: int = 1,
    quantiles: ArrayLike = (0.25, 0.5, 0.75),
) -> DescriptiveStatistics:
    """Сводка 1D-выборки с n > ddof, ddof = 0 или 1.

    quantiles — 1D-последовательность уровней в [0,1], допускает пустоту
    и повторы. Ошибки данных — как у mean; ddof — как у variance,
    уровни — как у quantile. Входные объекты не изменяются.
    """
    correction = degrees_of_freedom(ddof)
    values = sample(data, min_size=correction + 1)
    levels = sample(quantiles, min_size=0)
    for level in levels:
        quantile_level(level)
    estimates = _quantiles(values, levels)
    sample_variance = _variance(values, correction)
    return DescriptiveStatistics(
        n=values.size,
        mean=_mean(values),
        median=_quantiles(values, np.array([0.5]))[0],
        minimum=float(np.min(values)),
        maximum=float(np.max(values)),
        variance=sample_variance,
        standard_deviation=sqrt(sample_variance),
        ddof=correction,
        quantiles=tuple(zip(map(float, levels), estimates)),
    )


def mean_confidence_interval(
    data: ArrayLike, *, confidence: float = 0.95
) -> ConfidenceInterval:
    """Двусторонний интервал среднего по Стьюденту, n >= 2.

    Для независимой нормальной выборки интервал точен; для остальных
    распределений приближён. Нижняя граница не обрезается до нуля.
    У константы границы равны среднему. Уровень confidence строго в (0,1).
    Ошибки данных — как у mean, типа/диапазона уровня — TypeError/ValueError.
    """
    values = sample(data, min_size=2)
    level = confidence_level(confidence)
    estimate = _mean(values)
    with arithmetic():
        # isf исключает округление 1-alpha/2 до единицы при c около 1.
        critical = finite_result(t.isf((1.0 - level) / 2.0, values.size - 1))
        half = finite_result(
            critical * (sqrt(_variance(values, 1)) / sqrt(values.size))
        )
        lower = finite_result(estimate - half)
        upper = finite_result(estimate + half)
    return ConfidenceInterval(
        estimate, lower, upper, level, "student_t", values.size
    )


def proportion_confidence_interval(
    successes: int, trials: int, *, confidence: float = 0.95
) -> ConfidenceInterval:
    """Двусторонний интервал Уилсона для доли независимых успехов.

    trials >= 1, 0 <= successes <= trials, оба целые (не bool),
    confidence строго в (0,1). Оценка и границы безразмерны.
    TypeError — неверный тип; ValueError — диапазон, NaN/Inf/переполнение.
    Нулевое/полное число успехов не заменяет интервал точечной оценкой.
    """
    n = integer(trials, "trials", minimum=1)
    k = integer(successes, "successes")
    if k > n:
        raise ValueError("successes: число успехов не должно превышать trials")
    level = confidence_level(confidence)
    count = real_number(n, "trials")
    with arithmetic():
        estimate = k / n
        z = finite_result(norm.isf((1.0 - level) / 2.0))
        z2_over_n = z * z / count
        denominator = 1.0 + z2_over_n
        center = (estimate + z2_over_n / 2.0) / denominator
        half = (
            z * sqrt(estimate * (1.0 - estimate) + z2_over_n / 4.0)
            / sqrt(count) / denominator
        )
        # На краях ответ точный; внутри корректируется только округление.
        lower = 0.0 if k == 0 else max(0.0, finite_result(center - half))
        upper = 1.0 if k == n else min(1.0, finite_result(center + half))
    return ConfidenceInterval(estimate, lower, upper, level, "wilson", n, k)
