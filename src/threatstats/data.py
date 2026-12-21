"""Выборка с единицами и общая проверка данных визуализации/обмена."""

from dataclasses import dataclass, fields

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .models import scenarios
from .simulation import ExperimentMetadata, SimulationResult
from .validation import integer, sample


@dataclass(frozen=True, eq=False)
class LossSample:
    """Импортированная выборка losses с явными currency и period.

    Контейнер не подтверждает происхождение данных. Потребители повторно
    проверяют значения; load_csv возвращает read-only float64-массив.
    """

    losses: NDArray[np.float64]
    currency: str
    period: str


def unit(value: str, name: str) -> str:
    """Проверить непустую строку единицы без автоматического пересчёта."""
    if not isinstance(value, str):
        raise TypeError(f"{name}: требуется строка")
    if not value.strip():
        raise ValueError(f"{name}: пустая строка недопустима")
    return value


def _metadata(meta: ExperimentMetadata, n: int) -> None:
    if not isinstance(meta, ExperimentMetadata):
        raise TypeError("metadata: требуется ExperimentMetadata")
    if integer(meta.n_simulations, "n_simulations", minimum=2) != n:
        raise ValueError(
            "Размер выборки не совпадает с metadata.n_simulations"
        )
    models = scenarios(meta.scenarios)
    for model in models:
        # Конструкторы повторно проверяют даже намеренно изменённый dataclass.
        loss = type(model.loss)(
            **{f.name: getattr(model.loss, f.name) for f in fields(model.loss)}
        )
        params = {f.name: getattr(model, f.name) for f in fields(model)}
        params["loss"] = loss
        type(model)(**params)
    if (meta.currency, meta.period) != (models[0].currency, models[0].period):
        raise ValueError("Единицы metadata не совпадают со сценариями")
    if meta.seed is not None:
        integer(meta.seed, "seed")
    if (
        integer(meta.max_events, "max_events", minimum=1)
        > np.iinfo(np.intp).max
    ):
        raise ValueError("max_events превышает адресуемый диапазон")
    for name in (
        "rng",
        "algorithm",
        "sdk_version",
        "python_version",
        "numpy_version",
        "scipy_version",
    ):
        unit(getattr(meta, name), name)
    if not isinstance(meta.assumptions, tuple) or not meta.assumptions:
        raise ValueError("assumptions: требуется непустой кортеж строк")
    for item in meta.assumptions:
        unit(item, "assumptions")


def loss_data(
    data: ArrayLike | SimulationResult | LossSample,
    *,
    currency: str | None = None,
    period: str | None = None,
) -> LossSample:
    """Проверить неотрицательную выборку, единицы и структуру метаданных.

    Массиву нужны явные единицы; переопределение единиц контейнера запрещено.
    Проверка структурная, не доказывает генерацию данных по указанному seed.
    """
    if currency is not None:
        unit(currency, "currency")
    if period is not None:
        unit(period, "period")
    if isinstance(data, (SimulationResult, LossSample)):
        values = sample(data.losses)
        if isinstance(data, SimulationResult):
            _metadata(data.metadata, values.size)
            source_currency, source_period = (
                data.metadata.currency,
                data.metadata.period,
            )
        else:
            source_currency, source_period = data.currency, data.period
        if (currency is not None and currency != source_currency) or (
            period is not None and period != source_period
        ):
            raise ValueError("Переопределение единиц контейнера запрещено")
        currency, period = source_currency, source_period
    else:
        values = sample(data)
    currency = unit(currency, "currency")
    period = unit(period, "period")
    if np.any(values < 0):
        raise ValueError("Ущерб должен быть неотрицательным")
    return LossSample(values, currency, period)
