"""Реальные Tk smoke-тесты. На Linux запускаются под Xvfb, без него skip."""

from __future__ import annotations

import gc
from pathlib import Path
import time
from typing import Any
import weakref

import pytest

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from demo.app import Application

from demo.logic import PLOTS

pytestmark = pytest.mark.gui


def drive(app: Application, timeout: float = 25) -> None:
    end = time.monotonic() + timeout
    while app.session.busy and not app._closed and time.monotonic() < end:
        app.root.update()
        time.sleep(0.01)
    if not app._closed:
        app.root.update()
    assert not app.session.busy or app._closed, (
        "GUI-задача не завершилась вовремя"
    )


@pytest.fixture
def gui(monkeypatch: pytest.MonkeyPatch) -> Any:
    tk = pytest.importorskip("tkinter")
    from demo.app import Application

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Нет графического дисплея Tk: {exc}")
    app = Application(root)
    errors: list[str] = []
    monkeypatch.setattr(app, "_show_error", errors.append)
    root.update()
    app.vars["iterations"].set("200")
    yield app, errors
    app.close()


def test_five_tabs_defaults_and_editing(gui: Any) -> None:
    app, errors = gui
    assert len(app.notebook.tabs()) == 5
    assert app.vars["currency"].get() == "руб."
    assert len(app.scenarios) == 3
    app.vars["preset"].set("Фишинговые инциденты")
    app.load_preset()
    app.root.update()
    assert len(app.scenarios) == 1
    assert app.second_entry.instate(["disabled"])
    app.vars["first"].set("1000")
    assert app._draft_dirty
    app.edit_scenario()
    app.root.update()
    assert app.scenarios[0].first == 1000 and not app._draft_dirty
    app.vars["name"].set("Дополнительная учебная угроза")
    app.add_scenario()
    app.root.update()
    assert len(app.scenarios) == 2
    app.delete_scenario()
    app.root.update()
    assert len(app.scenarios) == 1
    app.reset()
    app.root.update()
    assert app.session.data is None and len(app.scenarios) == 3
    assert not errors


def test_simulation_reanalysis_and_stale_result(gui: Any) -> None:
    app, errors = gui
    app.run_button.invoke()
    assert app.session.busy and app.run_button.instate(["disabled"])
    with pytest.raises(RuntimeError):
        app.run()
    drive(app)
    assert app.session.analysis.summary.n == 200
    assert len(app.statistics_tree.get_children()) >= 10
    assert len(app.risk_tree.get_children()) == 8
    sample = app.session.data
    app.vars["confidence"].set("0.90")
    app.vars["threshold"].set("100000")
    assert app.session.analysis is None and app.session.data is sample
    app.recalculate()
    drive(app)
    assert app.session.analysis.confidence == 0.9
    assert app.session.data.losses.shape == sample.losses.shape
    app.run()
    app.vars["seed"].set(
        "42"
    )  # Защитная проверка программной правки во время задачи.
    drive(app)
    assert app.session.analysis is None and app.session.data is None
    assert "отброшен" in app.status.get()
    assert not errors


def test_repeated_plots_release_figures_and_keep_one_canvas(gui: Any) -> None:
    app, errors = gui
    app.run()
    drive(app)
    app.notebook.select(3)
    app.root.update()
    canvas_id = None
    reference = None
    for kind in PLOTS:
        app.vars["plot"].set(kind)
        app._plot_changed()
        app.plot()
        drive(app)
        assert app.figure is not None and app.canvas is not None
        if canvas_id is None:
            canvas_id = str(app.canvas.get_tk_widget())
            reference = weakref.ref(app.figure)
        else:
            assert str(app.canvas.get_tk_widget()) == canvas_id
        assert (
            len(app.plot_host.winfo_children()) == 2
        )  # подсказка + один Tk canvas
        assert app.save_plot_button.instate(["!disabled"])
    gc.collect()
    assert reference() is None
    app.vars["seed"].set("7")
    assert app.figure is None and app.save_plot_button.instate(["disabled"])
    assert not errors


def test_import_export_dialog_flows(
    gui: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app, errors = gui
    source = tmp_path / "импорт.csv"
    source.write_text("loss\n1\n2\n3\n", encoding="utf-8")
    monkeypatch.setattr(
        "demo.app.filedialog.askopenfilename", lambda **kwargs: str(source)
    )
    app.import_csv()
    drive(app)
    assert app.session.analysis.analytical is None
    assert "CSV" in app.session.analysis.analytical_note
    destination = tmp_path / "экспорт.csv"
    monkeypatch.setattr(
        "demo.app.filedialog.asksaveasfilename",
        lambda **kwargs: str(destination),
    )
    app.export("csv")
    drive(app)
    assert destination.exists() and destination.with_suffix(".json").exists()
    before = destination.read_bytes()
    monkeypatch.setattr(
        "demo.app.messagebox.askyesno", lambda *args, **kwargs: False
    )
    app.export("csv")
    assert not app.session.busy and destination.read_bytes() == before
    monkeypatch.setattr(
        "demo.app.messagebox.askyesno", lambda *args, **kwargs: True
    )
    app.export("csv")
    drive(app)
    destination = tmp_path / "отчёт.json"
    app.export("json")
    drive(app)
    assert destination.exists()
    app.notebook.select(3)
    app.root.update()
    app.plot()
    drive(app)
    destination = tmp_path / "график.png"
    app.export("png")
    drive(app)
    assert destination.read_bytes().startswith(b"\x89PNG")
    assert not errors


def test_errors_cancel_and_input_validation(
    gui: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app, errors = gui
    app.vars["iterations"].set("invalid")
    app.run_button.invoke()
    assert errors and not app.session.busy
    app.vars["iterations"].set("200")
    app.vars["first"].set("bad")
    with pytest.raises(ValueError):
        app.run()
    app.reset()
    app.root.update()
    app.vars["iterations"].set("1000000")
    app.run()
    app.cancel()
    assert not app.session.busy and app.runner.process is None
    monkeypatch.setattr(
        "demo.app.filedialog.askopenfilename",
        lambda **kwargs: str(tmp_path / "нет.csv"),
    )
    app.import_csv()
    drive(app)
    assert len(errors) >= 2 and app.runner.process is None
    monkeypatch.setattr(
        "demo.app.filedialog.askopenfilename", lambda **kwargs: ""
    )
    app.import_csv()
    assert not app.session.busy
    with pytest.raises(ValueError):
        app.recalculate()


def test_close_during_computation(gui: Any) -> None:
    app, errors = gui
    app.vars["iterations"].set("1000000")
    app.run()
    assert app.runner.process is not None
    start = time.monotonic()
    app.close()
    assert time.monotonic() - start < 3
    assert app.session.closed and app.runner.process is None
    app.close()
    assert not errors


def test_close_waits_for_file_publication(
    gui: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, errors = gui
    app.run()
    drive(app)
    destination = tmp_path / "итог.csv"
    monkeypatch.setattr(
        "demo.app.filedialog.asksaveasfilename",
        lambda **kwargs: str(destination),
    )
    app.export("csv")
    app.cancel()  # Запись не прерывается в середине публикации пары файлов.
    assert app.session.busy
    app.close()
    app.close()
    assert app._closing_after_export and not app._closed
    drive(app)
    assert app._closed and app.runner.process is None
    assert destination.exists() and destination.with_suffix(".json").exists()
    assert not list(tmp_path.glob(".threatstats-*"))
    assert not errors


@pytest.mark.parametrize("scale", [1.0, 1.5, 2.0])
def test_layout_at_1024_and_scaling(scale: float) -> None:
    tk = pytest.importorskip("tkinter")
    from demo.app import Application

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    root.tk.call("tk", "scaling", scale)
    app = Application(root)
    errors: list[str] = []
    app._show_error = errors.append
    try:
        root.geometry("1000x700")
        for tab in range(5):
            app.notebook.select(tab)
            root.update()
            assert app.notebook.winfo_width() <= 1000
        app.notebook.select(0)
        root.update()
        assert app.run_button.winfo_ismapped()
        assert (
            app.run_button.winfo_y() + app.run_button.winfo_height()
            <= app.run_button.master.winfo_height()
        )
        if scale == 2:
            app.vars["iterations"].set("100")
            app.run()
            drive(app)
            app.notebook.select(3)
            root.update()
            app.plot()
            drive(app)
            assert (
                app.canvas.get_tk_widget().winfo_width()
                <= app.plot_host.winfo_width()
            )
        assert not errors
    finally:
        app.close()


def test_close_after_export_error(
    gui: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, errors = gui
    app.run()
    drive(app)
    target = tmp_path / "нет каталога" / "результат.csv"
    monkeypatch.setattr(
        "demo.app.filedialog.asksaveasfilename", lambda **kwargs: str(target)
    )
    app.export("csv")
    app.close()
    drive(app)
    assert app._closed and errors and not target.exists()


def test_pending_canvas_callback_is_cancelled_by_owner(gui: Any) -> None:
    app, errors = gui
    app.run()
    drive(app)
    app.notebook.select(3)
    app.root.update()
    app.plot()
    drive(app)
    app.canvas.draw_idle()
    assert app.canvas._idle_draw_id is not None
    app._clear_plot()
    app.root.update()
    assert app.canvas._idle_draw_id is None and not errors


def test_million_iterations_keep_event_loop_alive(gui: Any) -> None:
    app, errors = gui
    app.vars["preset"].set("Фишинговые инциденты")
    app.load_preset()
    app.root.update()
    app.vars["iterations"].set("1000000")
    ticks: list[int] = []

    def heartbeat() -> None:
        ticks.append(1)
        if app.session.busy:
            app.root.after(10, heartbeat)

    app.run()
    app.root.after(10, heartbeat)
    drive(app)
    assert app.session.analysis.summary.n == 1_000_000
    assert not app.session.data.losses.flags.writeable
    assert len(ticks) > 3 and not errors


def test_progress_returns_to_zero_after_success_error_and_cancel(
    gui: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Индикатор не оставляет заполненный сегмент после любой развязки."""
    app, errors = gui
    app.run()
    app.progress.configure(value=37)
    drive(app)
    assert float(app.progress["value"]) == 0
    app.run()
    app.progress.configure(value=37)
    app.cancel()
    assert float(app.progress["value"]) == 0
    monkeypatch.setattr(
        "demo.app.filedialog.askopenfilename",
        lambda **kwargs: str(tmp_path / "missing.csv"),
    )
    app.import_csv()
    app.progress.configure(value=37)
    drive(app)
    assert errors and float(app.progress["value"]) == 0
