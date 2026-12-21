"""Прикладная логика без дисплея: параметры, пресеты, риски и файлы."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import threatstats as sdk

from demo.logic import (
    EVENTS,
    LOSSES,
    PLOTS,
    PRESETS,
    Scenario,
    analyze,
    analysis_parameters,
    build_figure,
    format_value,
    natural,
    number,
    run_simulation,
    save_analysis,
    scenario_from_form,
    settings_from_form,
)


def form() -> dict[str, str]:
    return dict(
        iterations="1000",
        seed="2026",
        currency="руб.",
        period="год",
        confidence="0.95",
        threshold="100000",
        name="Учебный сценарий",
        event="Бернулли",
        severity="Постоянный",
        parameter="0.5",
        first="1000",
        second="не используется",
    )


@pytest.mark.parametrize("name", tuple(PRESETS))
def test_presets_are_valid_and_reproducible(name: str) -> None:
    config = settings_from_form(form(), PRESETS[name])
    result = run_simulation(config)
    again = run_simulation(config)
    np.testing.assert_array_equal(result.data.losses, again.data.losses)
    assert result.summary.n == 1000
    assert result.analytical is not None
    assert result.mean_interval is not None
    assert result.absolute_error == abs(
        result.summary.mean - result.analytical
    )
    assert len(result.data.metadata.scenarios) == len(PRESETS[name])


@pytest.mark.parametrize("event", tuple(EVENTS))
@pytest.mark.parametrize("loss", tuple(LOSSES))
def test_editor_conversion(event: str, loss: str) -> None:
    fields = form() | dict(event=event, severity=loss, second="2")
    if loss == "Равномерный":
        fields["first"] = "1"
    elif loss == "Логнормальный":
        fields["first"] = "0,5"
    scenario = scenario_from_form(fields, "RUB", "year")
    assert (
        scenario.event == EVENTS[event] and scenario.severity == LOSSES[loss]
    )
    scenario.model("RUB", "year")


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf", "число", "", None])
def test_number_errors(bad: Any) -> None:
    with pytest.raises(ValueError):
        number(bad, "Параметр")


@pytest.mark.parametrize("bad", ["1.0", "-1", "True", "", "1e3", None])
def test_integer_errors(bad: Any) -> None:
    with pytest.raises(ValueError):
        natural(bad, "Число", 2)
    with pytest.raises(ValueError):
        natural("1", "Число", 2)


@pytest.mark.parametrize(
    "key,bad",
    [
        ("iterations", "1000001"),
        ("iterations", "1"),
        ("seed", "-1"),
        ("confidence", "1"),
        ("threshold", "-1"),
        ("currency", ""),
        ("period", ""),
    ],
)
def test_invalid_settings(key: str, bad: str) -> None:
    with pytest.raises(ValueError):
        settings_from_form(form() | {key: bad}, PRESETS[next(iter(PRESETS))])


def test_scenario_count_and_duplicates() -> None:
    with pytest.raises(ValueError):
        settings_from_form(form(), ())
    scenario = next(iter(PRESETS.values()))[0]
    with pytest.raises(ValueError):
        settings_from_form(form(), (scenario,) * 21)
    with pytest.raises(ValueError):
        settings_from_form(form(), (scenario, scenario))
    assert settings_from_form(form() | {"seed": ""}, (scenario,)).seed is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"name": ""},
        {"event": "bad"},
        {"severity": "bad"},
        {"parameter": "-1"},
        {"first": "-1"},
    ],
)
def test_invalid_editor(overrides: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        scenario_from_form(form() | overrides, "RUB", "year")
    with pytest.raises(ValueError):
        Scenario("name", "bad", "constant", 1, 1).model("RUB", "year")
    with pytest.raises(ValueError):
        Scenario("name", "poisson", "bad", 1, 1).model("RUB", "year")


def test_zero_analytic_and_import_without_model(tmp_path: Path) -> None:
    config = settings_from_form(
        form(), (Scenario("Нулевая", "bernoulli", "constant", 0, 10),)
    )
    result = run_simulation(config)
    assert result.analytical == result.absolute_error == 0
    assert result.relative_error is None
    assert "не определена" in result.analytical_note
    csv_path = tmp_path / "пример.csv"
    csv_path.write_text("loss\n1\n2\n", encoding="utf-8")
    imported = analyze(
        sdk.load_csv(csv_path, currency="RUB", period="year"), 0.95, 1
    )
    assert (
        imported.analytical
        is imported.absolute_error
        is imported.relative_error
        is None
    )
    assert "CSV" in imported.analytical_note
    single = analyze(sdk.LossSample(np.array([5.0]), "RUB", "year"), 0.95, 0)
    assert single.mean_interval is None and single.summary.ddof == 0


def test_unrepresentable_analytic_expectation() -> None:
    # Правдоподобные конечные данные не доказывают конечность ожидания модели.
    base = sdk.simulate(
        sdk.BernoulliThreat(1, sdk.ConstantLoss(1), "RUB", "year"), 2
    )
    huge = sdk.BernoulliThreat(0.1, sdk.LognormalLoss(1000, 1), "RUB", "year")
    data = sdk.SimulationResult(
        base.losses, replace(base.metadata, scenarios=(huge,))
    )
    result = analyze(data, 0.95, 0)
    assert (
        result.analytical is None
        and "не представимо" in result.analytical_note
    )


@pytest.mark.parametrize("kind", PLOTS)
def test_repeated_figure_building(kind: str) -> None:
    result = run_simulation(
        settings_from_form(form(), tuple(PRESETS.values())[1])
    )
    first = build_figure(result, kind)
    second = build_figure(result, kind)
    assert (
        first is not second and first.get_facecolor() == second.get_facecolor()
    )
    assert len(first.axes) == len(second.axes) == 1
    assert first.axes[0].title.get_color() == "#41474D"
    first.clear()
    second.clear()
    with pytest.raises(ValueError):
        build_figure(result, "unknown")


def test_export_and_formatting(tmp_path: Path) -> None:
    result = run_simulation(
        settings_from_form(form(), tuple(PRESETS.values())[1])
    )
    csv, json_path = save_analysis(
        result, "csv", tmp_path / "пример.csv", False
    )
    assert csv.exists() and json_path.exists()
    save_analysis(result, "json", tmp_path / "отчёт.json", False)
    save_analysis(result, PLOTS[0], tmp_path / "график.png", False)
    with pytest.raises(FileExistsError):
        save_analysis(result, "csv", csv, False)
    save_analysis(result, "csv", csv, True)
    assert format_value(None) == "Недоступно"
    assert format_value(1000) == "1 000"
    assert format_value(1.25) == "1.25"
    assert analysis_parameters("0,95", "0") == (0.95, 0)


def test_user_facing_errors() -> None:
    from demo.logic import user_error

    assert "не найден" in user_error(
        FileNotFoundError(2, "missing", "пример.csv")
    )
    assert "Нет доступа" in user_error(
        PermissionError(13, "denied", "пример.csv")
    )
    assert "существует" in user_error(FileExistsError("exists"))
    assert "Уровень доверия:" in user_error(
        ValueError("confidence: 0 < c < 1")
    )
