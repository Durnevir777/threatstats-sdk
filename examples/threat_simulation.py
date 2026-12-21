"""Синтетический годовой ущерб от инцидентов восстановления доступа.

Запуск после установки SDK: python examples/threat_simulation.py.
Частота и тяжесть заданы для учебного примера, а не получены из инцидентов.
"""

from math import log

from threatstats import (
    LognormalLoss,
    PoissonThreat,
    analytical_expected_loss,
    exceedance_probability,
    expected_loss,
    simulate,
)


def main() -> None:
    """Сопоставить Monte Carlo с аналитическим ожиданием на одном периоде."""
    threat = PoissonThreat(
        rate=1.5,
        loss=LognormalLoss(mu=log(50_000), sigma=0.6),
        currency="RUB",
        period="year",
    )
    result = simulate(threat, 100_000, seed=2026)
    mean_loss = expected_loss(result)
    exceedance = exceedance_probability(result, threshold=250_000)
    print(f"Синтетическая модель: {result.metadata.scenarios}")
    print(f"Единицы: {result.metadata.currency}/{result.metadata.period}")
    print(f"Аналитическое ожидание: {analytical_expected_loss(threat):.2f}")
    print(f"Monte Carlo: {mean_loss.estimate:.2f}")
    print(f"95% интервал: [{mean_loss.lower:.2f}, {mean_loss.upper:.2f}]")
    print(f"P(L > 250000): {exceedance.estimate:.4f}")
    print(f"95% Уилсон: [{exceedance.lower:.4f}, {exceedance.upper:.4f}]")
    print(f"Seed: {result.metadata.seed}; RNG: {result.metadata.rng}")


if __name__ == "__main__":
    main()
