# ThreatStats SDK

Python-библиотека для расчёта и визуализации статистических оценок при
моделировании угроз информационной безопасности.

Тема курсовой работы: «Разработка SDK: библиотека Python для расчёта и
визуализации статистических оценок при моделировании угроз».

## Текущий статус

Версия **0.1.0** — каркас проекта (этап 1). Доступны установка пакета и импорт
версии. Статистические алгоритмы, моделирование, импорт/экспорт и GUI пока
не реализованы. Требования: [PROJECT_SPEC.md](PROJECT_SPEC.md).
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

## Структура

```text
src/threatstats/   # устанавливаемый SDK; сейчас только версия и py.typed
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
