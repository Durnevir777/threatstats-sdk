"""Внутренние проверки данных; входные объекты не изменяются."""

from collections.abc import Iterator
from contextlib import contextmanager
from math import isfinite
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray


def real_number(value: Real, name: str) -> float:
    """Преобразовать вещественный скаляр в конечный float, исключая bool."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name}: требуется вещественное число, не bool")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name}: значение не представимо в float64") from exc
    if not isfinite(result):
        raise ValueError(f"{name}: требуется конечное число")
    return result


def integer(value: int, name: str, *, minimum: int = 0) -> int:
    """Проверить целый счётчик (в том числе NumPy), исключая bool."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name}: требуется целое число, не bool")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name}: значение должно быть >= {minimum}")
    return result


def degrees_of_freedom(ddof: int) -> int:
    """Разрешить только поправки дисперсии 0 и 1."""
    result = integer(ddof, "ddof")
    if result not in (0, 1):
        raise ValueError("ddof: допустимы только 0 и 1")
    return result


def confidence_level(confidence: Real) -> float:
    """Проверить уровень доверия в открытом интервале (0, 1)."""
    result = real_number(confidence, "confidence")
    if not 0.0 < result < 1.0:
        raise ValueError("confidence: требуется 0 < confidence < 1")
    return result


def quantile_level(q: Real) -> float:
    """Проверить уровень квантиля в замкнутом интервале [0, 1]."""
    result = real_number(q, "q")
    if not 0.0 <= result <= 1.0:
        raise ValueError("q: требуется 0 <= q <= 1")
    return result


def sample(data: ArrayLike, *, min_size: int = 1) -> NDArray[np.float64]:
    """Вернуть копию одномерной конечной вещественной выборки float64.

    Ошибки типов элементов дают TypeError; размерности, длины, конечности
    и представимости в float64 — ValueError. Маски не отбрасываются молча.
    """
    if isinstance(data, (str, bytes, bool, np.bool_, np.ma.MaskedArray)):
        raise TypeError("data: требуется числовая выборка без маски")
    # Первая конверсия выявляет неоднородную вложенность. Вторая сохраняет
    # исходные типы элементов, включая bool в смешанных Python-списках.
    shape = np.asarray(data).shape
    if not shape and not isinstance(data, (Real, np.ndarray)):
        raise TypeError("data: требуется числовая последовательность/массив")
    if len(shape) != 1:
        raise ValueError("data: требуется одномерная выборка")
    if shape[0] < min_size:
        raise ValueError(f"data: требуется не менее {min_size} наблюдений")
    if isinstance(data, np.ndarray) and data.dtype.kind in "iuf":
        # Готовые числовые массивы проверяются векторно без object-копии.
        objects = data
    else:
        objects = np.asarray(data, dtype=object)
        for item in objects:
            if isinstance(item, (bool, np.bool_)) or not isinstance(
                item, Real
            ):
                raise TypeError("data: нужны вещественные элементы, не bool")
    try:
        with np.errstate(over="raise", invalid="raise"):
            result = np.array(objects, dtype=np.float64, copy=True)
    except (OverflowError, FloatingPointError) as exc:
        raise ValueError("data: значение не представимо в float64") from exc
    if not np.isfinite(result).all():
        raise ValueError("data: NaN, Inf и переполнение float64 недопустимы")
    return result


@contextmanager
def arithmetic() -> Iterator[None]:
    """Преобразовать вычислительное переполнение в понятную ValueError."""
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            yield
        except (FloatingPointError, OverflowError) as exc:
            raise ValueError("Вычисление выходит за диапазон float64") from exc


def finite_result(value: float) -> float:
    """Не выпускать неконечный результат из численной библиотеки."""
    result = float(value)
    if not isfinite(result):
        raise ValueError("Результат не представим конечным числом float64")
    return result
