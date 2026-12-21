"""Проверка 10⁶ периодов: время и пик памяти, отслеживаемой tracemalloc.

Запуск: python benchmarks/million_iterations.py. Не является временным
нормативом CI; измерения включают генерацию и отдельно анализ результата.
"""

import platform
from math import log
from time import perf_counter
import tracemalloc

from threatstats import (
    BernoulliThreat,
    LognormalLoss,
    PoissonThreat,
    UniformLoss,
    analytical_expected_loss,
    exceedance_probability,
    expected_loss,
    simulate,
)


def main() -> None:
    """Измерить сумму двух независимых учебных сценариев без экспорта."""
    models = (
        PoissonThreat(2, UniformLoss(100, 500), "RUB", "year"),
        BernoulliThreat(0.1, LognormalLoss(log(1000), 0.5), "RUB", "year"),
    )
    tracemalloc.start()
    start = perf_counter()
    result = simulate(models, 1_000_000, seed=2026)
    simulated = perf_counter()
    mean_loss = expected_loss(result)
    probability = exceedance_probability(result, 1000)
    finished = perf_counter()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"ОС: {platform.platform()}; процессор: {platform.machine()}")
    print(f"Окружение: {result.metadata}")
    print(f"Симуляция: {simulated - start:.6f} s")
    print(f"Анализ: {finished - simulated:.6f} s")
    print(f"Выборка: {result.losses.nbytes} bytes")
    print(f"Пик tracemalloc: {peak} bytes (не полный RSS процесса)")
    print(f"E[L] аналитически: {analytical_expected_loss(models):.6f}")
    print(f"E[L] Monte Carlo: {mean_loss.estimate:.6f}")
    print(f"P(L > 1000): {probability.estimate:.6f}")


if __name__ == "__main__":
    main()
