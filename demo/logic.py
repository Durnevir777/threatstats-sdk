"""Прикладная логика демонстрации без Tkinter и собственных формул SDK."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, log
from pathlib import Path
import re
from typing import Any

import threatstats as sdk

MAX_ITERATIONS = 1_000_000
MAX_SCENARIOS = 20
EVENTS = {"Бернулли": "bernoulli", "Пуассон": "poisson"}
LOSSES = {
    "Постоянный": "constant",
    "Равномерный": "uniform",
    "Логнормальный": "lognormal",
}
PLOTS = (
    "Распределение ущерба",
    "Эмпирическая функция распределения",
    "Сходимость среднего",
    "Вероятность превышения",
)


def number(text: str, name: str) -> float:
    """Прочитать конечное число; разрешить десятичную запятую интерфейса."""
    try:
        value = float(text.strip().replace(",", "."))
    except (ValueError, AttributeError) as exc:
        raise ValueError(f"{name}: введите число") from exc
    if not isfinite(value):
        raise ValueError(f"{name}: требуется конечное число")
    return value


def natural(text: str, name: str, minimum: int = 0) -> int:
    """Прочитать целое десятичное число без bool/дробной части."""
    if not isinstance(text, str) or not re.fullmatch(r"[0-9]+", text.strip()):
        raise ValueError(f"{name}: введите целое число >= {minimum}")
    value = int(text)
    if value < minimum:
        raise ValueError(f"{name}: требуется значение >= {minimum}")
    return value


@dataclass(frozen=True)
class Scenario:
    """Именованный демонстрационный сценарий; числа проверяются SDK."""

    name: str
    event: str
    severity: str
    parameter: float
    first: float
    second: float = 0.0

    def model(self, currency: str, period: str) -> Any:
        """Создать модель через публичные конструкторы SDK."""
        if not self.name.strip():
            raise ValueError("Название сценария не должно быть пустым")
        if self.severity == "constant":
            loss = sdk.ConstantLoss(self.first)
        elif self.severity == "uniform":
            loss = sdk.UniformLoss(self.first, self.second)
        elif self.severity == "lognormal":
            loss = sdk.LognormalLoss(self.first, self.second)
        else:
            raise ValueError("Выберите поддерживаемое распределение ущерба")
        if self.event == "bernoulli":
            return sdk.BernoulliThreat(self.parameter, loss, currency, period)
        if self.event == "poisson":
            return sdk.PoissonThreat(self.parameter, loss, currency, period)
        raise ValueError("Выберите модель Бернулли или Пуассона")


def scenario_from_form(
    form: dict[str, str], currency: str, period: str
) -> Scenario:
    """Преобразовать поля редактора; неиспользуемое поле второй величины
    игнорируется.
    """
    try:
        event, severity = EVENTS[form["event"]], LOSSES[form["severity"]]
    except KeyError as exc:
        raise ValueError(
            "Выберите модель события и распределение ущерба"
        ) from exc
    result = Scenario(
        form["name"].strip(),
        event,
        severity,
        number(form["parameter"], "Вероятность / интенсивность"),
        number(form["first"], "Параметр ущерба"),
        0.0
        if severity == "constant"
        else number(form["second"], "Второй параметр ущерба"),
    )
    result.model(currency, period)
    return result


@dataclass(frozen=True)
class Settings:
    """Проверенный снимок параметров запуска, без обращений к виджетам."""

    scenarios: tuple[Scenario, ...]
    iterations: int
    seed: int | None
    currency: str
    period: str
    confidence: float
    threshold: float


def analysis_parameters(
    confidence: str, threshold: str
) -> tuple[float, float]:
    """Проверить параметры оценок с помощью публичного API SDK."""
    level = number(confidence, "Уровень доверия")
    limit = number(threshold, "Порог ущерба")
    sdk.proportion_confidence_interval(0, 1, confidence=level)
    sdk.exceedance_probability([0], limit, confidence=level)
    return level, limit


def settings_from_form(
    form: dict[str, str], scenarios: tuple[Scenario, ...]
) -> Settings:
    """Проверить параметры GUI; лимиты ресурсов не изменяют контракт SDK."""
    n = natural(form["iterations"], "Количество итераций", 2)
    if n > MAX_ITERATIONS:
        raise ValueError("В демонстрации разрешено до 1 000 000 итераций")
    if not 1 <= len(scenarios) <= MAX_SCENARIOS:
        raise ValueError("Добавьте от 1 до 20 сценариев")
    if len({s.name for s in scenarios}) != len(scenarios):
        raise ValueError("Названия сценариев должны различаться")
    for scenario in scenarios:
        scenario.model(form["currency"], form["period"])
    seed = natural(form["seed"], "Seed") if form["seed"].strip() else None
    level, limit = analysis_parameters(form["confidence"], form["threshold"])
    return Settings(
        scenarios, n, seed, form["currency"], form["period"], level, limit
    )


_LEAK = Scenario(
    "Утечка конфиденциальных данных",
    "bernoulli",
    "lognormal",
    0.08,
    log(1_000_000),
    0.7,
)
_OUTAGE = Scenario(
    "Отказ информационной системы", "poisson", "uniform", 1.5, 50_000, 200_000
)
_PHISHING = Scenario("Фишинговые инциденты", "poisson", "constant", 4, 25_000)
PRESETS = {
    "Утечка конфиденциальных данных": (_LEAK,),
    "Отказ информационной системы": (_OUTAGE,),
    "Фишинговые инциденты": (_PHISHING,),
    "Несколько независимых угроз": (_LEAK, _OUTAGE, _PHISHING),
}


@dataclass(frozen=True)
class Analysis:
    """Снимок данных и оценок; аналитика отсутствует у импортированного CSV."""

    data: sdk.SimulationResult | sdk.LossSample
    summary: sdk.DescriptiveStatistics
    mean_interval: sdk.ConfidenceInterval | None
    exceedance: sdk.ExceedanceProbability
    analytical: float | None
    absolute_error: float | None
    relative_error: float | None
    analytical_note: str
    confidence: float
    threshold: float


def analyze(
    data: sdk.SimulationResult | sdk.LossSample,
    confidence: float,
    threshold: float,
) -> Analysis:
    """Рассчитать показатели исключительно публичными функциями SDK."""
    values = data.losses
    summary = sdk.describe(values, ddof=1 if len(values) >= 2 else 0)
    interval = (
        sdk.expected_loss(data, confidence=confidence)
        if len(values) >= 2
        else None
    )
    exceedance = sdk.exceedance_probability(
        data, threshold, confidence=confidence
    )
    analytical = None
    note = "Недоступно: CSV не содержит исходную вероятностную модель"
    if isinstance(data, sdk.SimulationResult):
        try:
            analytical = sdk.analytical_expected_loss(data.metadata.scenarios)
            note = "Модель известна; сценарии независимы"
        except ValueError as exc:
            note = f"Аналитическое ожидание не представимо: {exc}"
    absolute = None if analytical is None else abs(summary.mean - analytical)
    relative = (
        None
        if analytical is None or analytical == 0
        else absolute / abs(analytical)
    )
    if analytical == 0:
        note = (
            "Аналитическое ожидание равно нулю; относительная "
            "погрешность не определена"
        )
    return Analysis(
        data,
        summary,
        interval,
        exceedance,
        analytical,
        absolute,
        relative,
        note,
        confidence,
        threshold,
    )


def run_simulation(settings: Settings) -> Analysis:
    """Выполнить независимые сценарии с локальным RNG SDK."""
    models = tuple(
        s.model(settings.currency, settings.period) for s in settings.scenarios
    )
    result = sdk.simulate(models, settings.iterations, seed=settings.seed)
    return analyze(result, settings.confidence, settings.threshold)


def build_figure(analysis: Analysis, kind: str) -> Any:
    """Построить выбранный график SDK и применить приглушённую палитру GUI."""
    functions = dict(
        zip(
            PLOTS,
            (
                sdk.plot_distribution,
                sdk.plot_ecdf,
                sdk.plot_convergence,
                sdk.plot_exceedance,
            ),
        )
    )
    if kind not in functions:
        raise ValueError("Выберите тип графика")
    options = (
        {"confidence": analysis.confidence, "analytical": analysis.analytical}
        if kind == PLOTS[2]
        else {}
    )
    figure = functions[kind](analysis.data, **options)
    figure.set_size_inches(7.8, 4.5)
    figure.set_facecolor("#FAFAFA")
    for axis in figure.axes:
        axis.set_facecolor("#FAFAFA")
        for line in axis.lines:
            line.set_color(
                "#8798A3" if line.get_linestyle() == "--" else "#637D8D"
            )
        for patch in axis.patches:
            patch.set_facecolor("#8798A3")
        for collection in axis.collections:
            collection.set_facecolor("#AEBBC4")
        for spine in axis.spines.values():
            spine.set_color("#C5C7C9")
        for text in (axis.title, axis.xaxis.label, axis.yaxis.label):
            text.set_color("#41474D")
        axis.tick_params(colors="#41474D")
    return figure


def save_analysis(
    analysis: Analysis, kind: str, path: Path, overwrite: bool
) -> Any:
    """Экспортировать актуальный снимок через SDK; PNG строится в
    рабочем процессе.
    """
    options = dict(
        confidence=analysis.confidence,
        thresholds=[analysis.threshold],
        overwrite=overwrite,
    )
    if kind == "csv":
        return sdk.export_csv(analysis.data, path, **options)
    if kind == "json":
        return sdk.export_json(analysis.data, path, **options)
    figure = build_figure(analysis, kind)
    try:
        return sdk.export_png(figure, path, overwrite=overwrite)
    finally:
        figure.clear()


def format_value(value: float | int | None) -> str:
    """Компактный вывод с достаточной точностью и явной недоступностью."""
    if value is None:
        return "Недоступно"
    return (
        f"{value:.8g}"
        if isinstance(value, float)
        else f"{value:,}".replace(",", " ")
    )


def user_error(error: Exception) -> str:
    """Сообщение пользователю без traceback с диагностикой SDK."""
    if isinstance(error, FileNotFoundError):
        return f"Файл или каталог не найден: {error.filename or error}"
    if isinstance(error, FileExistsError):
        return f"Файл уже существует. Выберите другое имя: {error}"
    if isinstance(error, PermissionError):
        return f"Нет доступа к файлу или каталогу: {error.filename or error}"
    text = str(error)
    for name, label in (
        ("probability:", "Вероятность p:"),
        ("rate:", "Интенсивность λ:"),
        ("amount:", "Ущерб:"),
        ("sigma:", "Параметр σ:"),
        ("confidence:", "Уровень доверия:"),
        ("threshold:", "Порог ущерба:"),
        ("currency:", "Валюта:"),
        ("period:", "Период:"),
    ):
        text = text.replace(name, label)
    return text
