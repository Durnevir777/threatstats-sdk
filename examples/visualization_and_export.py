"""Полный учебный эксперимент: четыре графика, CSV и JSON, без GUI.

Запуск: python examples/visualization_and_export.py --output outputs/stage4
Существующие файлы защищены от перезаписи; выберите новый каталог.
"""

import argparse
from math import log
from pathlib import Path

from threatstats import (
    BernoulliThreat,
    PoissonThreat,
    ConstantLoss,
    LognormalLoss,
    analytical_expected_loss,
    expected_loss,
    exceedance_probability,
    export_csv,
    export_png,
    plot_distribution,
    plot_ecdf,
    plot_convergence,
    plot_exceedance,
    simulate,
)


def main() -> None:
    """Смоделировать синтетические инциденты и сохранить итоговые артефакты."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/stage4"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    models = (
        PoissonThreat(1.5, LognormalLoss(log(50_000), 0.6), "руб.", "год"),
        BernoulliThreat(0.1, ConstantLoss(200_000), "руб.", "год"),
    )
    result = simulate(models, 100_000, seed=2026)
    reference = analytical_expected_loss(models)
    print("Средний ущерб и интервал:", expected_loss(result))
    print("Строгое превышение:", exceedance_probability(result, 250_000))
    print("Аналитическое E[L]:", reference)
    print(
        "CSV и JSON:",
        export_csv(
            result, args.output / "ущерб.csv", thresholds=[0, 100_000, 250_000]
        ),
    )
    plots = {
        "распределение": plot_distribution(result),
        "функция_распределения": plot_ecdf(result),
        "сходимость": plot_convergence(result, analytical=reference),
        "превышение": plot_exceedance(result),
    }
    for name, figure in plots.items():
        print("PNG:", export_png(figure, args.output / f"{name}.png"))
        figure.clear()


if __name__ == "__main__":
    main()
