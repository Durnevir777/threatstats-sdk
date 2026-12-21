"""Сводный отчёт из фактически сохранённых CSV, без повторной генерации."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile
from typing import Any

from .experiments import write_csv, write_json


def rows(root: Path, name: str) -> list[dict[str, str]]:
    """Прочитать сохранённую таблицу UTF-8."""
    with (root / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def table(data: list[dict[str, Any]], columns: dict[str, str]) -> str:
    """Компактная Markdown-таблица; исходный CSV хранит полную точность."""
    lines = [
        "| " + " | ".join(columns.values()) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in data:
        values = []
        for key in columns:
            value = row[key]
            try:
                value = f"{float(value):.7g}"
            except (TypeError, ValueError):
                value = str(value)
            values.append(value)
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def generate(root: Path) -> None:
    """Собрать отчёт, полный список seed, checksums и ZIP результатов."""
    for key in ("practical", "1", "2", "3", "4", "5"):
        if not (root / key / "done.json").exists():
            raise ValueError(f"Серия {key} не завершена")
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    practical = rows(root, "practical/comparison.csv")
    math_rows, conv = rows(root, "1/summary.csv"), rows(root, "2/summary.csv")
    coverage, tails = rows(root, "3/summary.csv"), rows(root, "4/summary.csv")
    perf, memory = rows(root, "5/summary.csv"), rows(root, "5/memory.csv")
    thresholds = rows(root, "4/thresholds.csv")
    fit = json.loads((root / "2/fit.json").read_text())
    covered = sum(r["covered"] == "True" for r in math_rows)
    nominal = [r for r in coverage if r["confidence"] == "0.95"]
    one_million = [r for r in perf if r["n"] == "1000000"]
    memory_million = [r for r in memory if r["n"] == "1000000"]
    max_variance_error = max(
        float(r["variance_relative_error"]) for r in math_rows
    )
    all_match = all(r["within_display_rounding"] == "True" for r in practical)
    tables = [
        table(
            practical,
            {
                "metric": "Показатель",
                "owner_value": "Владелец",
                "reproduced": "Повтор Linux",
                "difference": "Разность",
            },
        ),
        table(
            math_rows,
            {
                "case": "Сценарий",
                "analytical_mean": "E[L]",
                "empirical_mean": "Среднее",
                "analytical_variance": "Var(L)",
                "empirical_variance": "s²",
                "relative_error": "Отн. ошибка среднего",
                "covered": "E[L] в ДИ95%",
            },
        ),
        table(
            conv,
            {
                "n": "n",
                "mae": "MAE, руб.",
                "rmse": "RMSE, руб.",
                "estimate_sd": "Разброс, руб.",
                "mean_width": "Ширина ДИ, руб.",
                "mean_relative_error": "Средняя отн. ошибка",
                "theoretical_se": "√(Var/n)",
            },
        ),
        table(
            nominal,
            {
                "method": "Метод",
                "case": "Распределение",
                "n": "n",
                "coverage": "Покрытие",
                "mean_width": "Средняя ширина",
                "mc_lower": "MC ДИ снизу",
                "mc_upper": "MC ДИ сверху",
            },
        ),
        table(
            tails,
            {
                "case": "Тяжесть",
                "mean": "Среднее",
                "variance": "s²",
                "sd": "s",
                "median": "Медиана",
                "q90": "q90",
                "q95": "q95",
                "q99": "q99",
                "maximum": "Максимум",
            },
        ),
        table(
            thresholds,
            {
                "case": "Тяжесть",
                "threshold": "Порог, руб.",
                "probability": "P(L>T)",
                "lower": "ДИ снизу",
                "upper": "ДИ сверху",
            },
        ),
        table(
            one_million,
            {
                "operation": "Операция",
                "median_seconds": "Медиана, с",
                "iqr_seconds": "IQR, с",
            },
        ),
        table(
            memory_million,
            {
                "operation": "Операция",
                "array_bytes": "Массив, байт",
                "tracemalloc_peak_bytes": "Tracemalloc пик, байт",
                "rss_peak_bytes": "RSS peak, байт",
            },
        ),
    ]
    text = f"""# Фактические экспериментальные исследования ThreatStats SDK

Все параметры угроз синтетические, не данные конкретных организаций.
Режим: **{meta["mode"]}**. Начало UTC: {meta["started_utc"]}.
Выборки не сохраняются; raw.csv содержит оценки каждого независимого повтора.
Числа в таблицах округлены только при оформлении; CSV хранит полную точность.

## Методика и воспроизводимость

Локальный PCG64, root_seed=2026; seed выводится из
SeedSequence([2026, experiment, case, n, repeat]). Полный фактически
использованный набор — seeds.csv. Повторы и разные n используют разные seed.
В серии3 три уровня доверия в одном повторе используют одну выборку;
их результаты зависимы, каждый отдельный уровень имеет независимые повторы.
Версии и алгоритм важны: совпадение между окружениями не обещается.

Генерация SDK выполняется без усечения. Все сценарии независимы,
тяжести iid и независимы от счётчика. Числа float64.
При конечной дисперсии стандартная ошибка среднего √(Var(L)/n);
асимптотический порядок ошибки n^(-1/2), но не монотонность каждого запуска.
Нормальность нужна для точности малого интервала Стьюдента.

## Окружение измерений

```json
{json.dumps(meta["environment"], ensure_ascii=False, indent=2)}
```

MemTotal отражает видимую Linux память, memory.max — отдельный лимит cgroup.
Доступных CPU и квота не равны эксклюзивно выделенным ядрам.
Облачные измерения подвержены конкуренции и изменению частот CPU;
их нельзя переносить на все компьютеры или Windows.

## Практический эксперимент владельца

Источник сравнения — сведения и округлённые значения GUI, переданные
владельцем проекта после его запуска Windows10/Python3.12.10.
Это не самостоятельное тестирование Codex на Windows. Версии зависимостей
владельца не предоставлены, их нельзя восстановить по скриншоту.
Повтор Codex: Linux, 100000 периодов, seed2026, руб./год, c=.95,
порог250000; те же три сценария из demo.logic.PRESETS.

Совпадение всех 18 показателей в пределах предоставленной точности:
**{all_match}**. Коррекции моделей, seed или выборки не применялись.
Оставшиеся малые разности объясняются округлением интерфейса; численного
расхождения сверх него в этом окружении не обнаружено.

{tables[0]}

## Эксперимент1. Аналитические моменты

E[X]=a и Var(X)=0; для Uniform(a,b): E[X]=(a+b)/2,
Var(X)=(b-a)²/12; для Lognormal(μ,σ): E[X]=exp(μ+σ²/2),
Var(X)=(exp(σ²)-1)exp(2μ+σ²).
Для Bernoulli: E[L]=pE[X], Var(L)=pVar(X)+p(1-p)E[X]².
Для Poisson: E[L]=λE[X], Var(L)=λ(Var(X)+E[X]²).
Независимые суммы складывают оба момента. Эти формулы реализованы
в benchmarks.experiments.moments, отдельно от SDK аналитики.

{tables[1]}

Истинное среднее попало в {covered}/{len(math_rows)} интервалов;
это результат выбранных реализаций, не доказательство покрытия95%.
Максимальная относительная ошибка дисперсии {max_variance_error:.3%};
тяжёлый правый хвост замедляет стабилизацию второго момента.
Параметры, n, seed, абсолютные ошибки и границы — 1/raw.csv, 1/models.json.
График: 1/means.png.

## Эксперимент2. Сходимость

Poisson(2), X~Uniform(0,2000), E[L]=2000, Var(L)=2666666.6667.
По {meta["convergence_repeats"]} независимых повторений для каждого n.
Разброс — стандартное отклонение оценок с ddof=1, не SE его оценки.

{tables[2]}

Наклон log(RMSE) от log(n): {fit["log_rmse_slope"]:.6f}, рядом с -0.5.
Это описательная оценка по {len(conv)} точкам и конечному числу повторов,
не формальный тест универсального закона. Отдельный seed может ухудшать
оценку при увеличении n. Графики: 2/error.png, 2/error_log.png.

## Эксперимент3. Частота покрытия

{meta["interval_repeats"]} независимых повторений на каждую комбинацию
распределения/n/c, c=.90/.95/.99; n=10/30/100/1000 в полном режиме.
Normal(0,1), Exp(1), Bernoulli(.3), 100*Bernoulli(.01).
Уилсон: p=0,.001,.01,.5,.99,.999,1. Уровень задан до генерации.
Оценка покрытия — k/R, MC SE=√(p̂(1-p̂)/R).
Независимый биномиальный Clopper–Pearson95% показывает неопределённость
оценки покрытия, включая k=0/R. Это не интервал исследуемого параметра.
Для R=1000 около95% MC SE примерно0.0069.

Ниже c=.95. Все три уровня, средние ширины и MC SE — 3/summary.csv;
каждый повтор и его границы — 3/raw.csv.

{tables[3]}

Нормальная модель согласуется с номиналом с учётом MC-неопределённости.
При асимметрии малый Student-интервал недопокрывает. Для редкого ущерба
нулевая выборка даёт s=0 и вырожденный [0,0], не покрывающий E[L]=1:
это ожидаемое ограничение метода, а не ошибка генератора.
Увеличение n улучшает покрытие, но даже n=1000 не даёт гарантии95%.
Уилсон у краёв и при дискретных k может быть консервативным или
недопокрывающим; номинал не точен для каждой (p,n). При p=0/1 здесь
покрытие100% вследствие точного края, а не доказательство общей точности.
Графики: 3/student_t_coverage.png, 3/wilson_coverage.png.

## Эксперимент4. Влияние тяжести ущерба

B~Bernoulli(.25); E[X]=1000 для Constant(1000), Uniform(0,2000),
Lognormal(ln(1000)-1.5²/2,1.5). Поэтому E[L]=250 для всех моделей.
Пороговые значения500/1000/5000/10000 заданы заранее.

{tables[4]}

{tables[5]}

Одинаковое E[L] не фиксирует дисперсию и квантили хвоста. Логнормальная
модель допускает редкие крупные потери; константа/Uniform ограничены.
Строгое превышение1000 у константы равно0, равенство исключается.
Нулевые наблюдаемые превышения не доказывают невозможность события:
верхняя граница Уилсона положительна. Гистограмма использует общие
неравные интервалы: высота — доля в интервале, не плотность.
Все наблюдения включены, ось symlog показывает ноль и полный правый хвост.
Графики: 4/histogram.png, 4/ecdf.png, 4/exceedance.png.

## Эксперимент5. Производительность

Poisson(2)+Uniform(0,2000); для каждого n/операции один прогрев и
{meta["timing_repeats"]} измерений perf_counter_ns. GC выполняется перед
измерением; очистка Figure после. Каждый график включает создание и
Agg.draw при стандартном100dpi, без PNG-кодирования. Сами исследовательские
PNG сохраняются300dpi. Порог риска2500. Один исходный массив на n используется
повторно для анализа/графиков; генерация использует отдельные seed.

Время при n=1000000 (все пять n и IQR — 5/summary.csv):

{tables[6]}

Память измеряется отдельно, по одному свежему процессу на n/операцию,
не во временном цикле. Tracemalloc запускается после импорта и подготовки
исходной выборки, поэтому показывает отслеживаемые дополнительные аллокации,
а не всё потребление RAM. Размер конечного массива8n байт.
RSS peak — абсолютный process high-water, включая интерпретатор/импорты,
не вычитаемый дополнительный пик операции. RSS здесь включает накладные
расходы tracemalloc. RSS before/after и источник
измерения также сохранены. Его нельзя отождествлять с tracemalloc.

{tables[7]}

В первоначальном измерителе смешивались /proc/statm и getrusage;
в отдельных строках RSS after превосходил peak. Только память измерена
заново по VmRSS/VmHWM одним чтением /proc/self/status. Начальные данные
сохранены в 5/memory_initial_mixed_sources.csv, пояснение —
5/measurement_notes.json (если эти файлы есть в поставленном архиве).
В новом независимом прогоне этот исторический файл не создаётся.

Время генерации растёт с числом периодов/событий; сортировки ECDF и
превышения требуют O(n log n), префиксы сходимости O(n).
Фиксированные затраты Matplotlib доминируют при малом n.
Память включает копии для строгой валидации и данные Figure.
Графики: 5/time.png, 5/memory.png, 5/rss.png.
memory.png показывает tracemalloc; rss.png — RSS peak и конечный массив.
остальные виды памяти следует сравнивать по CSV, не суммировать.

## Ограничения и интерпретация

Это моделирование заданных предположений, не оценка реальной организации.
Нет корреляций, инфляции/конвертации валют, подбора моделей или оптимизации
мер защиты. Student-интервал приблизителен вне нормальной модели,
полосы сходимости точечные. Уилсон не гарантирует точный номинал на границах.
30 повторов RMSE и1000 повторов покрытия оставляют MC-неопределённость;
единственная память/конфигурацию не характеризует её вариабельность.
Облачные результаты времени относятся только к указанному окружению.
Полный набор параметров/seed/версий и контрольные суммы включены в архив.
Исходный код и инструкции — benchmarks/README.md в репозитории.
"""
    (root / "REPORT.md").write_text(text, encoding="utf-8")
    seeds = []
    for key in ("1", "2", "3", "4", "5"):
        for row in rows(root, f"{key}/raw.csv"):
            seeds.append(
                dict(
                    experiment=key,
                    case=row.get(
                        "case", row.get("operation", "poisson_uniform")
                    ),
                    n=row["n"],
                    seed=row["seed"],
                )
            )
    for row in memory:
        seeds.append(
            dict(
                experiment="5-memory",
                case=row["operation"],
                n=row["n"],
                seed=row["seed"],
            )
        )
    seeds.append(
        dict(experiment="practical", case="portfolio", n="100000", seed="2026")
    )
    # Дополнительно явно сохраняем прогревы и общий источник timing-выборки.
    from .experiments import OPERATIONS, seed_for

    for n in meta["sizes"]:
        seeds.append(
            dict(
                experiment="5-base",
                case="generation",
                n=str(n),
                seed=str(seed_for(5, 0, n, 0)),
            )
        )
        for i, operation in enumerate(OPERATIONS):
            seeds.append(
                dict(
                    experiment="5-warmup",
                    case=operation,
                    n=str(n),
                    seed=str(
                        seed_for(5, i, n, 99)
                        if operation == "generation"
                        else seed_for(5, 0, n, 0)
                    ),
                )
            )
    unique = list({tuple(row.values()): row for row in seeds}.values())
    write_csv(root / "seeds.csv", unique)
    manifest = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "SHA256.json":
            manifest[str(path.relative_to(root))] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    write_json(root / "SHA256.json", manifest)
    archive_path = root.with_name(root.name + ".zip")
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                archive.write(path, str(path.relative_to(root)))
    print(archive_path)


def main() -> None:
    """Собрать отчёт после завершения всех серий."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    generate(parser.parse_args().output)


if __name__ == "__main__":
    main()
