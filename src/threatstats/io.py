"""UTF-8 CSV/JSON и PNG: проверка данных и защита от перезаписи."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import csv
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import tempfile
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from .data import LossSample, loss_data, unit
from .risk import exceedance_probability, expected_loss
from .simulation import SimulationResult
from .statistics import describe
from .validation import confidence_level, integer, sample

if TYPE_CHECKING:
    from matplotlib.figure import Figure

_NUMBER = re.compile(
    r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
)


def _path(path: str | Path, suffix: str) -> Path:
    if not isinstance(path, (str, Path)):
        raise TypeError("path: требуется str или pathlib.Path")
    result = Path(path)
    if result.suffix.lower() != suffix:
        raise ValueError(f"{result}: требуется расширение {suffix}")
    return result


def load_csv(
    path: str | Path,
    *,
    currency: str,
    period: str,
    column: str = "loss",
    delimiter: str = ",",
) -> LossSample:
    """Прочитать числовую колонку UTF-8 CSV (BOM разрешён) в LossSample.

    Валюта и период задаются явно, дополнительные колонки игнорируются.
    Пропуски/пустые строки/NaN/Inf/отрицательный ущерб дают ValueError
    с номером физической строки. OSError сохраняется, ошибки кодировки
    и синтаксиса CSV — ValueError с путём. Десятичный разделитель — точка.
    """
    source = _path(path, ".csv")
    unit(currency, "currency")
    unit(period, "period")
    unit(column, "column")
    if not isinstance(delimiter, str):
        raise TypeError("delimiter: требуется строка")
    if len(delimiter) != 1 or delimiter in '\r\n"':
        raise ValueError(
            "delimiter: требуется один символ, не перевод строки/кавычка"
        )
    values: list[float] = []
    try:
        with source.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, delimiter=delimiter, strict=True)
            header = next(reader, None)
            if (
                not header
                or len(set(header)) != len(header)
                or not all(name.strip() for name in header)
            ):
                raise ValueError(
                    f"{source}: строка 1: неверный/пустой заголовок"
                )
            if column not in header:
                raise ValueError(f"{source}: строка 1: нет колонки {column!r}")
            index = header.index(column)
            for row in reader:
                number = reader.line_num
                if len(row) != len(header):
                    raise ValueError(
                        f"{source}: строка {number}: неверное число ячеек"
                    )
                cell = row[index].strip()
                if not _NUMBER.fullmatch(cell):
                    raise ValueError(
                        f"{source}: строка {number}: неверное число"
                    )
                value = float(cell)
                if not np.isfinite(value) or value < 0:
                    raise ValueError(
                        f"{source}: строка {number}: неверный ущерб"
                    )
                values.append(value)
    except (UnicodeError, csv.Error) as exc:
        raise ValueError(
            f"{source}: строка {max(1, reader.line_num)}: "
            f"неверная кодировка UTF-8 или синтаксис CSV: {exc}"
        ) from exc
    if not values:
        raise ValueError(f"{source}: выборка пуста")
    array = np.array(values, dtype=np.float64)
    array.flags.writeable = False
    return LossSample(array, currency, period)


def _native(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _report(
    original: ArrayLike | SimulationResult | LossSample,
    data: LossSample,
    confidence: float,
    thresholds: ArrayLike,
    csv_reference: str | None,
) -> str:
    level = confidence_level(confidence)
    limits = sample(thresholds, min_size=0)
    summary = describe(data.losses, ddof=1 if data.losses.size >= 2 else 0)
    models: list[dict[str, Any]] = []
    if isinstance(original, SimulationResult):
        metadata = asdict(original.metadata)
        metadata.pop("scenarios")
        metadata["source"] = "simulation"
        for model in original.metadata.scenarios:
            parameters = asdict(model)
            parameters["loss"] = {
                "type": type(model.loss).__name__,
                "parameters": asdict(model.loss),
            }
            models.append(
                {"type": type(model).__name__, "parameters": parameters}
            )
    else:
        metadata = {
            "source": "sample",
            "n_simulations": data.losses.size,
            "currency": data.currency,
            "period": data.period,
        }
    report = {
        "schema_version": 1,
        "metadata": metadata,
        "model": models,
        "summary": asdict(summary),
        "confidence_intervals": {
            "mean_loss": (
                asdict(expected_loss(data.losses, confidence=level))
                if data.losses.size >= 2
                else None
            )
        },
        "thresholds": [
            asdict(
                exceedance_probability(data.losses, limit, confidence=level)
            )
            for limit in limits
        ],
        "sample_csv": csv_reference,
    }
    return (
        json.dumps(
            _native(report), ensure_ascii=False, allow_nan=False, indent=2
        )
        + "\n"
    )


def _publish(
    writers: Sequence[tuple[Path, Callable[[Path], object]]],
    overwrite: bool,
) -> None:
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite: требуется bool")
    for target, _ in writers:
        if not overwrite and target.exists():
            raise FileExistsError(f"Файл уже существует: {target}")
    staged: list[tuple[Path, Path]] = []
    published: list[Path] = []
    try:
        for target, writer in writers:
            fd, name = tempfile.mkstemp(
                prefix=".threatstats-", dir=target.parent
            )
            os.close(fd)
            temporary = Path(name)
            staged.append((temporary, target))
            writer(temporary)
        for temporary, target in staged:
            if overwrite:
                os.replace(temporary, target)
            else:
                # Атомарное создание без гонки exists -> open('w').
                os.link(temporary, target)
            published.append(target)
    except BaseException:
        if not overwrite:
            for target in published:
                target.unlink(missing_ok=True)
        raise
    finally:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)


def export_csv(
    data: ArrayLike | SimulationResult | LossSample,
    path: str | Path,
    *,
    currency: str | None = None,
    period: str | None = None,
    confidence: float = 0.95,
    thresholds: ArrayLike = (),
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Сохранить iteration,loss и обязательный JSON-отчёт рядом с CSV.

    Возвращает (csv_path, json_path). Числа записываются repr(float),
    обеспечивая round-trip float64. Метаданные проверяются до записи.
    Файлы не перезаписываются без overwrite=True. Родитель должен существовать.
    Ошибки данных — TypeError/ValueError; файлов — OSError и его подклассы.
    """
    target = _path(path, ".csv")
    companion = target.with_suffix(".json")
    values = loss_data(data, currency=currency, period=period)
    report = _report(data, values, confidence, thresholds, target.name)

    def write_csv(temporary: Path) -> None:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("iteration", "loss"))
            writer.writerows(
                (i, repr(float(x))) for i, x in enumerate(values.losses, 1)
            )

    _publish(
        [
            (target, write_csv),
            (companion, lambda p: p.write_text(report, encoding="utf-8")),
        ],
        overwrite,
    )
    return target, companion


def export_json(
    data: ArrayLike | SimulationResult | LossSample,
    path: str | Path,
    *,
    currency: str | None = None,
    period: str | None = None,
    confidence: float = 0.95,
    thresholds: ArrayLike = (),
    csv_path: str | Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Сохранить JSON-отчёт schema_version=1 без NaN/Infinity.

    csv_path опционально ссылается на уже существующий CSV; значения должны
    совпадать в исходном порядке. Путь сохраняется относительно JSON.
    Сырые данные не встраиваются. Единицы/ошибки — как у export_csv.
    """
    target = _path(path, ".json")
    values = loss_data(data, currency=currency, period=period)
    reference = None
    if csv_path is not None:
        csv_file = _path(csv_path, ".csv")
        imported = load_csv(
            csv_file, currency=values.currency, period=values.period
        )
        if not np.array_equal(values.losses, imported.losses):
            raise ValueError(
                "Выборка CSV не совпадает с экспортируемыми данными"
            )
        reference = os.path.relpath(
            csv_file.absolute(), target.parent.absolute()
        )
    report = _report(data, values, confidence, thresholds, reference)
    _publish(
        [(target, lambda p: p.write_text(report, encoding="utf-8"))], overwrite
    )
    return target


def export_png(
    figure: Figure,
    path: str | Path,
    *,
    dpi: int = 150,
    overwrite: bool = False,
) -> Path:
    """Сохранить Figure в PNG без открытия окна, dpi — положительный int.

    Не закрывает Figure. Перезапись только при overwrite=True;
    типы/значения — TypeError/ValueError, файлы — OSError.
    """
    from .visualization import _require_figure

    figure = _require_figure(figure)
    target = _path(path, ".png")
    resolution = integer(dpi, "dpi", minimum=1)
    _publish(
        [
            (
                target,
                lambda p: figure.savefig(
                    p, format="png", dpi=resolution, facecolor="white"
                ),
            )
        ],
        overwrite,
    )
    return target
