"""Monte Carlo суммарного ущерба с локальным PCG64 и блоками событий."""

from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import version
from platform import python_version

import numpy as np
import scipy
from numpy.typing import NDArray

from .models import (
    BernoulliThreat,
    ConstantLoss,
    LognormalLoss,
    ThreatModel,
    UniformLoss,
    scenarios,
)
from .validation import arithmetic, integer

_BLOCK_SIZE = 65_536
_ALGORITHM = "compound-v1-block65536"


@dataclass(frozen=True)
class ExperimentMetadata:
    """Параметры, единицы, предположения и окружение эксперимента.

    Порядок scenarios значим для воспроизводимости; max_events — лимит
    ресурсов с отказом, а не усечение распределения. seed=None невоспроизводим.
    """

    scenarios: tuple[ThreatModel, ...]
    n_simulations: int
    seed: int | None
    currency: str
    period: str
    max_events: int
    rng: str
    algorithm: str
    sdk_version: str
    python_version: str
    numpy_version: str
    scipy_version: str
    assumptions: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class SimulationResult:
    """losses: 1D float64-выборка ущерба за период; metadata: параметры.

    simulate возвращает массив с writeable=False. Прямой конструктор —
    контейнер, без валидации; функции risk повторно проверяют выборку.
    """

    losses: NDArray[np.float64]
    metadata: ExperimentMetadata


def _draw_loss(
    model: UniformLoss | LognormalLoss, size: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    with arithmetic():
        if isinstance(model, UniformLoss):
            values = rng.uniform(model.low, model.high, size)
        else:
            # ConstantLoss обрабатывается умножением counts в simulate.
            values = rng.lognormal(model.mu, model.sigma, size)
        if not np.isfinite(values).all():
            raise ValueError("Ущерб не представим в float64: переполнение")
        if isinstance(model, LognormalLoss) and np.any(values == 0):
            raise ValueError(
                "Логнормальный ущерб округлился до нуля в float64"
            )
        return values


def simulate(
    model: ThreatModel | Sequence[ThreatModel],
    n_simulations: int,
    *,
    seed: int | None = None,
    max_events: int = 10_000_000,
) -> SimulationResult:
    """Сумма независимых сценариев за один период, m >= 2.

    seed — неотрицательный int или None; RNG только локальный PCG64.
    Результат в currency за period; параметры сохраняются в metadata.
    Выборки событий/тяжестей генерируются блоками до 65536 элементов.
    При превышении max_events (всех событий эксперимента) расчёт прерывается
    ValueError без результата. Типы — TypeError; диапазоны, переполнение,
    предел Poisson NumPy/int64 — ValueError. Входы не изменяются.
    """
    models = scenarios(model)
    n = integer(n_simulations, "n_simulations", minimum=2)
    budget = integer(max_events, "max_events", minimum=1)
    if n > np.iinfo(np.intp).max // 8 or budget > np.iinfo(np.intp).max:
        raise ValueError("Размер эксперимента превышает адресуемый диапазон")
    seed_value = None if seed is None else integer(seed, "seed")
    rng = np.random.Generator(np.random.PCG64(seed_value))
    losses = np.zeros(n, dtype=np.float64)
    events_used = 0
    with arithmetic():
        for threat in models:
            for start in range(0, n, _BLOCK_SIZE):
                size = min(_BLOCK_SIZE, n - start)
                if isinstance(threat, BernoulliThreat):
                    counts = rng.binomial(1, threat.probability, size)
                else:
                    counts = rng.poisson(threat.rate, size)
                # Python int исключает переполнение суммы counts в int64.
                total = sum(map(int, counts))
                events_used += total
                if events_used > budget:
                    raise ValueError(
                        "Превышен max_events; увеличьте лимит или измените "
                        "параметры эксперимента (события не усекались)"
                    )
                block = losses[start : start + size]
                if isinstance(threat.loss, ConstantLoss):
                    block += counts * threat.loss.amount
                elif total:
                    cumulative = np.cumsum(counts, dtype=np.int64)
                    for offset in range(0, total, _BLOCK_SIZE):
                        positions = np.arange(
                            offset,
                            min(offset + _BLOCK_SIZE, total),
                            dtype=np.int64,
                        )
                        owners = np.searchsorted(
                            cumulative, positions, side="right"
                        )
                        draws = _draw_loss(threat.loss, positions.size, rng)
                        np.add.at(block, owners, draws)
                if not np.isfinite(block).all():
                    raise ValueError("Суммарный ущерб не представим в float64")
    losses.flags.writeable = False
    metadata = ExperimentMetadata(
        scenarios=models,
        n_simulations=n,
        seed=seed_value,
        currency=models[0].currency,
        period=models[0].period,
        max_events=budget,
        rng="PCG64",
        algorithm=_ALGORITHM,
        sdk_version=version("threatstats"),
        python_version=python_version(),
        numpy_version=np.__version__,
        scipy_version=scipy.__version__,
        assumptions=(
            "independent_scenarios",
            "iid_severities",
            "severity_independent_of_count",
        ),
    )
    return SimulationResult(losses, metadata)
