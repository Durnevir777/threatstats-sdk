# ThreatStats SDK

Python-библиотека для расчёта и визуализации статистических оценок при
моделировании угроз информационной безопасности.

Тема курсовой работы: «Разработка SDK: библиотека Python для расчёта и
визуализации статистических оценок при моделировании угроз».

## Текущий статус

Версия **0.1.0**, этап 3: описательная статистика, интервалы, модели
Bernoulli/Poisson, Monte Carlo и оценки риска с валидацией данных.
Визуализация, импорт/экспорт и GUI пока не реализованы. Требования: [PROJECT_SPEC.md](PROJECT_SPEC.md).
Ход разработки: [PROGRESS.md](PROGRESS.md).

## Требования и установка

Целевая и проверяемая версия — Python 3.12, ОС — Linux и Windows.
Метаданные допускают Python >= 3.12; более новые версии пока не проверяются.
NumPy, SciPy и Matplotlib устанавливаются как зависимости будущего SDK.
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

## Разработка и проверки

```bash
python -m pip install -e ".[dev]"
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
Порог покрытия строк и ветвей — 95%; предупреждения в тестах считаются ошибками.

## Структура

```text
src/threatstats/   # устанавливаемый SDK: валидация, статистика, типы результатов
tests/            # автоматические тесты
demo/             # место для будущего приложения Tkinter
examples/         # примеры использования
benchmarks/       # будущие измерения производительности
docs/             # документация и решения
```

Правила разработки: [AGENTS.md](AGENTS.md).
Ядро должно работать без GUI и без открытия окон при импорте.
Лицензия пока не выбрана владельцем; лицензионные разрешения этим README
не устанавливаются.
