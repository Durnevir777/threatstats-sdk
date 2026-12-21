# ThreatStats SDK

Python-библиотека для расчёта и визуализации статистических оценок при
моделировании угроз информационной безопасности.

Тема курсовой работы: «Разработка SDK: библиотека Python для расчёта и
визуализации статистических оценок при моделировании угроз».

## Текущий статус

Версия **0.1.0**, этап 6: описательная статистика, интервалы, модели
Bernoulli/Poisson, Monte Carlo и оценки риска с валидацией данных.
Добавлены четыре графика и обмен CSV/JSON/PNG. Добавлено отдельное демонстрационное приложение Tkinter/ttk. Требования: [PROJECT_SPEC.md](PROJECT_SPEC.md).
Ход разработки: [PROGRESS.md](PROGRESS.md).

## Требования и установка

Целевая и проверяемая версия — Python 3.12, ОС — Linux и Windows.
Метаданные допускают Python >= 3.12; более новые версии пока не проверяются.
NumPy, SciPy и Matplotlib устанавливаются как зависимости SDK.
Tkinter понадобится только демонстрационному приложению; он поставляется
с Python либо устанавливается средствами ОС, а не через pip.

Установка из исходников (публикация на PyPI пока не выполнялась):

```bash
git clone https://github.com/Durnevir777/threatstats-sdk.git
cd threatstats-sdk
python -m venv .venv
```

Активация окружения в Linux/macOS:

```bash
source .venv/bin/activate
```

В Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

После активации:

```bash
python -m pip install .
python -c "import threatstats; print(threatstats.__version__)"
```

Ожидаемая версия: `0.1.0`. Минимальный пример:

```python
import threatstats

print(threatstats.__version__)
```

## Статистическое ядро

```python
from threatstats import (
    describe,
    mean_confidence_interval,
    proportion_confidence_interval,
)

summary = describe([1, 2, 4, 5])
print(summary.mean)                 # 3.0
print(summary.variance)             # 3.3333333333333335
print(summary.quantiles)            # ((0.25, 1.75), (0.5, 3.0), (0.75, 4.25))
print(mean_confidence_interval([1, 3], confidence=0.5))
print(proportion_confidence_interval(successes=3, trials=10))
```

Также доступны `mean`, `median`, `minimum`, `maximum`, `variance`,
`standard_deviation`, `quantile`. Сводка и дисперсия по умолчанию требуют
не менее двух наблюдений (`ddof=1`); для `ddof=0` допустимо одно.
Строки, bool (включая смешанные списки), complex, NaN и Inf отклоняются.
Ошибки типов дают TypeError, диапазонов/размерности/переполнения — ValueError.

Интервал среднего точен для независимых нормальных наблюдений; иначе
он приближён. Нижняя граница не обрезается до нуля. Интервал Уилсона
применяется к независимым испытаниям с общей вероятностью успеха.
Полные сигнатуры, структуры результатов и численные ограничения:
[документация API](docs/api.md).

## Моделирование риска

```python
from threatstats import (
    PoissonThreat, UniformLoss, simulate, expected_loss,
    analytical_expected_loss, exceedance_probability,
)

model = PoissonThreat(
    rate=2, loss=UniformLoss(100, 500), currency="RUB", period="year"
)
result = simulate(model, 100_000, seed=2026)
print(analytical_expected_loss(model))       # 600.0 RUB/year
print(expected_loss(result))                # среднее и интервал Стьюдента
print(exceedance_probability(result, 1000))  # строго P(L > 1000), Уилсон
print(result.metadata)                      # параметры и окружение
```

Поддерживаются ConstantLoss, UniformLoss, LognormalLoss и BernoulliThreat.
Для суммы независимых сценариев передайте список моделей с одинаковыми
currency и period. Используется только локальный PCG64; повторяемость
требует одинаковых seed, параметров, порядка сценариев, алгоритма и версий.
`max_events=10_000_000` ограничивает число событий на весь эксперимент:
при превышении выдаётся ошибка, события и ущерб не усекаются.

[Контракты и предположения моделей](docs/simulation.md).
Практический учебный пример: `python examples/threat_simulation.py`.
Проверка миллиона периодов: `python benchmarks/million_iterations.py`.
Оба скрипта работают после установки SDK и не записывают файлы.

## Визуализация и файлы

Используя `result` и `model` из предыдущего примера:

```python
from pathlib import Path
from threatstats import plot_convergence, export_png, export_csv, load_csv

folder = Path("outputs/example")
folder.mkdir(parents=True, exist_ok=True)
figure = plot_convergence(result, analytical=analytical_expected_loss(model))
export_png(figure, folder / "сходимость.png")
csv_path, json_path = export_csv(result, folder / "ущерб.csv", thresholds=[1000])
loaded = load_csv(csv_path, currency="RUB", period="year")
figure.clear()
```

Также доступны `plot_distribution`, `plot_ecdf`, `plot_exceedance` и
`export_json`. Графики возвращают Figure, поддерживают Axes, используют
DejaVu Sans с кириллицей и не открывают окна. `matplotlib.pyplot` и Tkinter
не загружаются при импорте SDK. Сходимость считается по готовой выборке.

CSV сохраняется вместе с JSON, содержащим единицы, модели и метаданные.
Существующие файлы защищены: перезапись только с `overwrite=True`.
[Контракты графиков и форматов](docs/visualization_io.md).
Полный пример с четырьмя PNG:
`python examples/visualization_and_export.py --output outputs/stage4`.

## Демонстрационное приложение

Из корня репозитория после установки SDK и при наличии Tkinter/дисплея:

```bash
python -m demo.app
```

Пять вкладок: моделирование, статистика, риск, четыре графика и сведения
о программе. Редактор угроз, синтетические примеры, импорт CSV, экспорт
CSV/JSON/PNG; фоновые процессы, отмена и защита от устаревших результатов.
Ядро SDK остаётся независимым от GUI; demo не включается в wheel.

[Руководство приложения](demo/README.md) ·
[Установка на Windows для начинающих](docs/windows_demo.md).

## Разработка и проверки

```bash
python -m pip install -e ".[dev]"
python -m ruff check src tests demo examples benchmarks
python -m pytest
python -m pytest --cov=threatstats --cov-report=term-missing
python -m build
```

Последняя команда создаёт sdist (`.tar.gz`) и wheel (`.whl`) в `dist/`;
wheel по умолчанию собирается из sdist в изолированном окружении.
Проверка собранного wheel после установки зависимостей командами выше:

```bash
python -m pip install --no-index --find-links=dist --force-reinstall --no-deps threatstats
python -I -c "import threatstats; print(threatstats.__version__)"
python -m pytest
python -m pip check
```

GitHub Actions выполняет проверки на Python 3.12 в Ubuntu и Windows.
Локальный Linux-запуск не подтверждает результат Windows CI.
Порог покрытия ядра — 95%; GUI измеряется отдельно. Предупреждения тестов — ошибки.
Для полного GUI-прогона на Linux используйте Xvfb; без дисплея GUI smoke-тесты
пропускаются. Отдельно: `python -m pytest tests/demo --cov=demo --cov-fail-under=0`.

## Структура

```text
src/threatstats/   # устанавливаемый SDK: валидация, статистика, типы результатов
tests/            # автоматические тесты
demo/             # демонстрация Tkinter/ttk как отдельный клиент SDK
examples/         # примеры использования
benchmarks/       # измерения производительности
docs/             # документация и решения
```

Правила разработки: [AGENTS.md](AGENTS.md).
Ядро должно работать без GUI и без открытия окон при импорте.
Лицензия пока не выбрана владельцем; лицензионные разрешения этим README
не устанавливаются.


## Итоговый аудит и экспериментальные материалы

Этап6: математические контракты и утверждённый GUI-дизайн сохранены.
Выполнены пять полных серий на синтетических моделях: проверка моментов,
сходимость (30 повторов/n), покрытие интервалов (1000 повторов/комбинацию),
влияние хвоста и производительность (прогрев+10 повторов/конфигурацию).
Результаты показывают в том числе недопокрытие Student при редких событиях:
это приближённый интервал, не гарантия точности произвольной модели.

- [Итоговый технический отчёт](docs/final_report.md).
- [Матрица требований](docs/requirements_matrix.md).
- [Архитектура и алгоритмы Mermaid](docs/architecture.md).
- [Ручная приёмка владельцем: Windows10/Python3.12.10,14/14](docs/windows_acceptance.md).
- [Исследования: команды Windows/Linux](benchmarks/README.md).
- [Фактические таблицы и аналитический отчёт](docs/experiments/results/REPORT.md).
- [Известные ограничения](docs/limitations.md).

Из корня checkout после установки:

```bash
python -m benchmarks.experiments --mode full --output outputs/full
python -m benchmarks.report outputs/full
```

Для проверки запуска используйте `--mode quick` с другим output.
ZIP создаётся рядом с output; raw/PNG/большие выборки не включаются в Git.
