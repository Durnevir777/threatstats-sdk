"""Ревизии состояния и реальные изолированные процессы."""

from pathlib import Path
import time
from typing import Any

import pytest

from demo.jobs import JobRunner, Request, execute
from demo.logic import PRESETS, PLOTS, settings_from_form
from demo.state import Session, Ticket


def config(iterations: str = "20") -> Any:
    return settings_from_form(
        dict(
            iterations=iterations,
            seed="4",
            currency="RUB",
            period="year",
            confidence="0.95",
            threshold="0",
        ),
        next(iter(PRESETS.values())),
    )


def wait(runner: JobRunner) -> tuple[bool, Any]:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        result = runner.poll()
        if result is not None:
            return result
        time.sleep(0.02)
    runner.close()
    raise AssertionError("Рабочий процесс не завершился за 20 секунд")


def test_state_revision_cancellation_and_closed() -> None:
    session = Session()
    ticket = session.begin("simulate")
    assert session.busy
    with pytest.raises(RuntimeError):
        session.begin("simulate")
    session.invalidate(drop_data=True)
    assert not session.finish(ticket, object()) and not session.busy
    current = session.begin("plot")
    assert not session.finish(Ticket(99, 0, "plot"), object())
    assert session.finish(current, object())
    session.data = "sample"
    session.invalidate(drop_data=False)
    assert session.data == "sample" and session.analysis is None
    session.cancel()
    session.close()
    session.close()
    assert session.closed and session.data is None
    with pytest.raises(RuntimeError):
        session.begin("plot")
    assert not session.finish(current, object())


def test_execute_all_commands_and_import(tmp_path: Path) -> None:
    result = execute(Request("simulate", (config(),)))
    session = Session()
    token = session.begin("simulate")
    assert session.finish(token, result)
    assert session.data is result.data and session.analysis is result
    updated = execute(Request("analyze", (result.data, 0.9, 10)))
    assert updated.confidence == 0.9
    figure = execute(Request("plot", (updated, PLOTS[0])))
    figure.clear()
    csv_path, _ = execute(
        Request("export", (updated, "csv", tmp_path / "a.csv", False))
    )
    imported = execute(
        Request("import", (csv_path, "RUB", "year", "loss", ",", 0.95, 0))
    )
    assert imported.analytical is None
    with pytest.raises(ValueError):
        execute(Request("unknown", ()))


def test_process_results_errors_and_repeated_jobs() -> None:
    runner = JobRunner()
    assert runner.poll() is None
    runner.start(Request("simulate", (config(),)))
    with pytest.raises(RuntimeError):
        runner.start(Request("simulate", (config(),)))
    ok, result = wait(runner)
    assert ok and result.summary.n == 20 and runner.process is None
    runner.start(Request("unknown", ()))
    ok, message = wait(runner)
    assert not ok and "Неизвестная" in message
    runner.close()
    runner.close()


def test_forced_child_failure_and_cancel() -> None:
    runner = JobRunner()
    runner.start(Request("simulate", (config("1000000"),)))
    process = runner.process
    process.terminate()
    process.join(timeout=2)
    ok, error = wait(runner)
    assert not ok and "процесс" in error
    runner.start(Request("simulate", (config("1000000"),)))
    process = runner.process
    runner.close()
    assert runner.process is None and runner.poll() is None
