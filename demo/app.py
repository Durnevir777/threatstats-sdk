"""Tkinter/ttk клиент SDK. Запуск из корня: python -m demo.app."""

from __future__ import annotations

import multiprocessing as mp
from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk, font
from typing import Any, Callable

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import threatstats as sdk

from .jobs import JobRunner, Request
from .logic import (
    Analysis,
    EVENTS,
    LOSSES,
    PLOTS,
    PRESETS,
    Scenario,
    analysis_parameters,
    format_value,
    scenario_from_form,
    settings_from_form,
    user_error,
)
from .state import Session

BACKGROUND = "#F0F0F0"
WORKSPACE = "#FAFAFA"
TEXT = "#41474D"
BORDER = "#C5C7C9"
ACCENT = "#8798A3"
DELIMITERS = {"Запятая": ",", "Точка с запятой": ";", "Табуляция": "\t"}


class ScrollArea(ttk.Frame):
    """Прокрутка длинной формы при малом окне/высоком DPI, без
    глобальных bindings.
    """

    def __init__(self, parent: tk.Misc) -> None:
        super().__init__(parent)
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(
            self, background=BACKGROUND, highlightthickness=0
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        vertical = ttk.Scrollbar(
            self, orient="vertical", command=self.canvas.yview
        )
        horizontal = ttk.Scrollbar(
            self, orient="horizontal", command=self.canvas.xview
        )
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        self.canvas.configure(
            yscrollcommand=vertical.set, xscrollcommand=horizontal.set
        )
        self.content = ttk.Frame(self.canvas, padding=8)
        self.window = self.canvas.create_window(
            0, 0, window=self.content, anchor="nw"
        )
        self.content.bind("<Configure>", self._content_changed)
        self.canvas.bind("<Configure>", self._size_changed)

    def _content_changed(self, event: tk.Event) -> None:
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _size_changed(self, event: tk.Event) -> None:
        self.canvas.itemconfigure(
            self.window, width=max(event.width, self.content.winfo_reqwidth())
        )


class Application:
    """Пять вкладок, единственный worker, обновления Tk только из
    after/mainloop.
    """

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.session = Session()
        self.runner = JobRunner()
        self.scenarios: list[Scenario] = []
        self.inputs: list[ttk.Widget] = []
        self.result_buttons: list[ttk.Button] = []
        self.recalculate_buttons: list[ttk.Button] = []
        self.canvas: FigureCanvasTkAgg | None = None
        self.figure: Any = None
        self._poll_id: str | None = None
        self._suppress = True
        self._draft_dirty = False
        self._closed = False
        self._closing_after_export = False
        self.vars = {
            key: tk.StringVar(root)
            for key in (
                "name",
                "event",
                "severity",
                "parameter",
                "first",
                "second",
                "iterations",
                "seed",
                "currency",
                "period",
                "confidence",
                "threshold",
                "preset",
                "plot",
                "column",
                "delimiter",
            )
        }
        self.status = tk.StringVar(root, "Готово")
        self.source = tk.StringVar(root, "Нет актуальных данных")
        self.analytical_note = tk.StringVar(
            root, "Выполните моделирование или импортируйте CSV"
        )
        self._style()
        if (
            font.nametofont("TkDefaultFont", root=root).measure(
                "Моделирование"
            )
            <= 0
        ):
            raise RuntimeError(
                "Системный Tk не отображает кириллицу. В Linux установите "
                "шрифты (например, xfonts-base для X11 Tk без Xft) и "
                "перезапустите X-сервер. Подробнее: demo/README.md."
            )
        root.title(f"ThreatStats SDK {sdk.__version__} — моделирование угроз")
        dpi_factor = max(1.0, float(root.tk.call("tk", "scaling")) / (96 / 72))
        width = min(
            1000, max(760, root.winfo_screenwidth() - round(24 * dpi_factor))
        )
        height = min(
            700, max(540, root.winfo_screenheight() - round(80 * dpi_factor))
        )
        root.geometry(f"{width}x{height}")
        root.minsize(760, 540)
        root.configure(background=BACKGROUND)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        self._toolbar()
        self.notebook = ttk.Notebook(root)
        self.notebook.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 6))
        self.tabs = [ttk.Frame(self.notebook, padding=8) for _ in range(5)]
        for frame, label in zip(
            self.tabs,
            (
                "Моделирование",
                "Статистика",
                "Оценка риска",
                "Визуализация",
                "О программе",
            ),
        ):
            self.notebook.add(frame, text=label)
        self._model_tab()
        self._statistics_tab()
        self._risk_tab()
        self._plot_tab()
        self._about_tab()
        self._status_bar()
        for key in (
            "iterations",
            "seed",
            "currency",
            "period",
            "column",
            "delimiter",
        ):
            self.vars[key].trace_add(
                "write", lambda *args: self._invalidate(True)
            )
        for key in ("confidence", "threshold"):
            self.vars[key].trace_add(
                "write", lambda *args: self._invalidate(False)
            )
        for key in (
            "name",
            "event",
            "severity",
            "parameter",
            "first",
            "second",
        ):
            self.vars[key].trace_add("write", self._draft_changed)
        self.reset()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.report_callback_exception = self._callback_error

    def _style(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            ".",
            background=BACKGROUND,
            foreground=TEXT,
            bordercolor=BORDER,
            lightcolor=BORDER,
            darkcolor=BORDER,
            font="TkDefaultFont",
        )
        style.configure("TButton", padding=(9, 4))
        style.map(
            "TButton",
            background=[("active", "#E0E5E8")],
            foreground=[("disabled", "#737A80")],
        )
        style.configure("TEntry", fieldbackground=WORKSPACE, padding=2)
        style.configure("TCombobox", fieldbackground=WORKSPACE, padding=2)
        style.map("TCombobox", fieldbackground=[("readonly", WORKSPACE)])
        style.configure("TNotebook.Tab", padding=(12, 6))
        style.map("TNotebook.Tab", background=[("selected", WORKSPACE)])
        style.configure(
            "Treeview",
            background=WORKSPACE,
            fieldbackground=WORKSPACE,
            rowheight=26,
            foreground=TEXT,
        )
        style.map(
            "Treeview",
            background=[("selected", "#D9E1E6")],
            foreground=[("selected", TEXT)],
        )
        style.configure("Treeview.Heading", background="#E6E9EB", padding=5)
        style.configure("TProgressbar", background=ACCENT)

    def _button(
        self,
        parent: tk.Misc,
        label: str,
        command: Callable[[], None],
        *,
        result: bool = False,
    ) -> ttk.Button:
        button = ttk.Button(
            parent, text=label, command=lambda: self._safe(command)
        )
        self.inputs.append(button)
        if result:
            self.result_buttons.append(button)
        return button

    def _field(
        self,
        parent: tk.Misc,
        key: str,
        width: int = 16,
        choices: tuple[str, ...] | None = None,
    ) -> ttk.Widget:
        if choices is None:
            widget = ttk.Entry(
                parent, textvariable=self.vars[key], width=width
            )
        else:
            widget = ttk.Combobox(
                parent,
                textvariable=self.vars[key],
                values=choices,
                state="readonly",
                width=width,
            )
        self.inputs.append(widget)
        return widget

    def _toolbar(self) -> None:
        toolbar = ttk.Frame(self.root, padding=8)
        toolbar.grid(row=0, column=0, sticky="ew")
        self._button(toolbar, "Импорт CSV…", self.import_csv).pack(
            side="left", padx=(0, 6)
        )
        self._button(
            toolbar,
            "Экспорт CSV + JSON…",
            lambda: self.export("csv"),
            result=True,
        ).pack(side="left", padx=3)
        self._button(
            toolbar, "Экспорт JSON…", lambda: self.export("json"), result=True
        ).pack(side="left", padx=3)
        self._button(toolbar, "Сброс параметров", self.reset).pack(
            side="right"
        )

    def _table(
        self,
        parent: tk.Misc,
        columns: tuple[str, ...],
        headings: tuple[str, ...],
        widths: tuple[int, ...],
        height: int,
    ) -> ttk.Treeview:
        frame = ttk.Frame(parent)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        frame.grid(sticky="nsew")
        tree = ttk.Treeview(
            frame,
            columns=columns,
            show="headings",
            height=height,
            selectmode="browse",
        )
        for column, heading, width in zip(columns, headings, widths):
            tree.heading(column, text=heading)
            tree.column(
                column, width=width, minwidth=min(100, width), stretch=True
            )
        tree.grid(row=0, column=0, sticky="nsew")
        v = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        h = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        v.grid(row=0, column=1, sticky="ns")
        h.grid(row=1, column=0, sticky="ew")
        tree.configure(yscrollcommand=v.set, xscrollcommand=h.set)
        return tree

    def _model_tab(self) -> None:
        tab = self.tabs[0]
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(0, weight=1)
        area = ScrollArea(tab)
        area.grid(sticky="nsew")
        body = area.content
        body.columnconfigure(0, weight=1)
        preset = ttk.LabelFrame(
            body, text="Синтетические демонстрационные сценарии", padding=8
        )
        preset.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        preset.columnconfigure(0, weight=1)
        self._field(preset, "preset", 40, tuple(PRESETS)).grid(
            row=0, column=0, sticky="ew", padx=(0, 8)
        )
        self._button(preset, "Загрузить пример", self.load_preset).grid(
            row=0, column=1
        )
        editor = ttk.Frame(body)
        editor.grid(row=1, column=0, sticky="nsew")
        editor.columnconfigure(0, weight=3)
        editor.columnconfigure(1, weight=2)
        listing = ttk.LabelFrame(editor, text="Независимые угрозы", padding=8)
        listing.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        listing.columnconfigure(0, weight=1)
        listing.rowconfigure(0, weight=1)
        self.scenario_tree = self._table(
            listing,
            ("name", "event", "severity"),
            ("Название", "События", "Ущерб"),
            (300, 90, 125),
            3,
        )
        self.scenario_tree.bind("<<TreeviewSelect>>", self._select_scenario)
        self.inputs.append(self.scenario_tree)
        form = ttk.LabelFrame(
            editor, text="Редактор выбранного сценария", padding=8
        )
        form.grid(row=0, column=1, sticky="nsew")
        form.columnconfigure(1, weight=1)
        labels = (
            "Название",
            "Модель события",
            "Распределение",
            "p или λ за период",
            "Ущерб / low / μ",
            "high / σ",
        )
        keys = ("name", "event", "severity", "parameter", "first", "second")
        for row, (label, key) in enumerate(zip(labels, keys)):
            field_label = ttk.Label(form, text=label)
            field_label.grid(
                row=row, column=0, sticky="w", padx=(0, 8), pady=1
            )
            if key in ("parameter", "first", "second"):
                setattr(self, key + "_label", field_label)
            choices = (
                tuple(EVENTS)
                if key == "event"
                else tuple(LOSSES)
                if key == "severity"
                else None
            )
            widget = self._field(form, key, 19, choices)
            widget.grid(row=row, column=1, sticky="ew", pady=1)
            if key == "second":
                self.second_entry = widget
        operations = ttk.Frame(body)
        operations.grid(row=2, column=0, sticky="ew", pady=8)
        for i, (label, command) in enumerate(
            (
                ("Добавить", self.add_scenario),
                ("Сохранить правки", self.edit_scenario),
                ("Удалить выбранный", self.delete_scenario),
            )
        ):
            self._button(operations, label, command).grid(
                row=0, column=i, padx=(0, 8)
            )
        settings = ttk.LabelFrame(body, text="Эксперимент и импорт", padding=8)
        settings.grid(row=3, column=0, sticky="ew")
        for column, (label, key, width) in enumerate(
            (
                ("Итераций (до 1 000 000)", "iterations", 13),
                ("Seed (пусто: случайный)", "seed", 17),
                ("Валюта", "currency", 12),
                ("Период", "period", 12),
            )
        ):
            settings.columnconfigure(column, weight=1)
            ttk.Label(settings, text=label).grid(
                row=0, column=column, sticky="w", padx=4
            )
            self._field(settings, key, width).grid(
                row=1, column=column, sticky="ew", padx=4, pady=4
            )
        ttk.Label(settings, text="Колонка CSV").grid(
            row=2, column=0, sticky="w", padx=4
        )
        self._field(settings, "column", 13).grid(
            row=2, column=1, sticky="ew", padx=4
        )
        ttk.Label(settings, text="Разделитель CSV").grid(
            row=2, column=2, sticky="w", padx=4
        )
        self._field(settings, "delimiter", 22, tuple(DELIMITERS)).grid(
            row=2, column=3, sticky="ew", padx=4
        )
        footer = ttk.Frame(tab, padding=(0, 6))
        footer.grid(row=1, column=0, sticky="ew")
        footer.columnconfigure(1, weight=1)
        self.run_button = self._button(
            footer, "Запустить моделирование", self.run
        )
        self.run_button.grid(row=0, column=0, padx=(0, 12), sticky="w")
        self.overview = ttk.Label(
            footer,
            text="Нет актуальных данных",
            wraplength=650,
            justify="left",
        )
        self.overview.grid(row=0, column=1, sticky="ew")
        footer.bind(
            "<Configure>",
            lambda event: self.overview.configure(
                wraplength=max(
                    180, event.width - self.run_button.winfo_reqwidth() - 24
                )
            ),
        )

    def _statistics_tab(self) -> None:
        tab = self.tabs[1]
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)
        controls = ttk.LabelFrame(tab, text="Параметры оценивания", padding=10)
        controls.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        ttk.Label(controls, text="Уровень доверия (0 < c < 1)").pack(
            side="left", padx=(0, 8)
        )
        self._field(controls, "confidence", 10).pack(side="left")
        button = self._button(controls, "Пересчитать оценки", self.recalculate)
        button.pack(side="left", padx=10)
        self.recalculate_buttons.append(button)
        table = ttk.Frame(tab)
        table.grid(row=1, column=0, sticky="nsew")
        table.rowconfigure(0, weight=1)
        table.columnconfigure(0, weight=1)
        self.statistics_tree = self._table(
            table,
            ("measure", "value"),
            ("Показатель", "Значение"),
            (440, 360),
            14,
        )
        note = ttk.Label(
            tab,
            text=(
                "Дисперсия: ddof=1 (при n=1 — ddof=0). Интервал "
                "среднего приближён для ненормальных данных."
            ),
            wraplength=850,
        )
        note.grid(row=2, column=0, sticky="ew", pady=10)
        tab.bind(
            "<Configure>",
            lambda event: note.configure(
                wraplength=max(200, event.width - 24)
            ),
        )

    def _risk_tab(self) -> None:
        tab = self.tabs[2]
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)
        controls = ttk.LabelFrame(
            tab, text="Строгое превышение: P(L > T)", padding=10
        )
        controls.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        ttk.Label(controls, text="Порог ущерба T").pack(
            side="left", padx=(0, 8)
        )
        self._field(controls, "threshold", 16).pack(side="left")
        button = self._button(controls, "Обновить оценки", self.recalculate)
        button.pack(side="left", padx=10)
        self.recalculate_buttons.append(button)
        table = ttk.Frame(tab)
        table.grid(row=1, column=0, sticky="nsew")
        table.rowconfigure(0, weight=1)
        table.columnconfigure(0, weight=1)
        self.risk_tree = self._table(
            table,
            ("measure", "value"),
            ("Показатель", "Значение"),
            (440, 360),
            11,
        )
        note = ttk.Label(
            tab,
            textvariable=self.analytical_note,
            wraplength=850,
            justify="left",
        )
        note.grid(row=2, column=0, sticky="ew", pady=10)
        tab.bind(
            "<Configure>",
            lambda event: note.configure(
                wraplength=max(200, event.width - 24)
            ),
        )

    def _plot_tab(self) -> None:
        tab = self.tabs[3]
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)
        controls = ttk.Frame(tab)
        controls.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        controls.columnconfigure(0, weight=1)
        selector = self._field(controls, "plot", 39, PLOTS)
        selector.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        selector.bind(
            "<<ComboboxSelected>>", lambda event: self._plot_changed()
        )
        self._button(controls, "Построить", self.plot, result=True).grid(
            row=0, column=1, padx=4
        )
        self.save_plot_button = self._button(
            controls, "Сохранить PNG…", lambda: self.export("png"), result=True
        )
        self.save_plot_button.grid(row=0, column=2, padx=4)
        self.plot_host = ttk.Frame(tab)
        self.plot_host.grid(row=1, column=0, sticky="nsew")
        self.plot_host.columnconfigure(0, weight=1)
        self.plot_host.rowconfigure(0, weight=1)
        self.plot_hint = ttk.Label(
            self.plot_host,
            text="Выполните расчёт и выберите график.",
            anchor="center",
        )
        self.plot_hint.grid(row=0, column=0, sticky="nsew")

    def _about_tab(self) -> None:
        tab = self.tabs[4]
        tab.columnconfigure(0, weight=1)
        area = ScrollArea(tab)
        area.pack(fill="both", expand=True)
        text = (
            f"ThreatStats SDK {sdk.__version__}\n\n"
            "Python-библиотека для статистических оценок и "
            "визуализации при моделировании угроз информационной "
            "безопасности.\n\n"
            "Методы: описательная статистика, линейные квантили, "
            "интервалы среднего по Стьюденту и доли по Уилсону, "
            "Monte Carlo.\n\n"
            "Модели: Бернулли (не более одного события) и Пуассон "
            "(число событий); постоянный, равномерный и "
            "логнормальный ущерб.\n\n"
            "Зависимости: Python 3.12+, NumPy, SciPy, Matplotlib; "
            "приложение — Tkinter/ttk. Ядро SDK независимо от GUI.\n\n"
            "Предположения: независимые сценарии, iid тяжести "
            "ущерба, независимость числа событий и тяжести. Валюта "
            "и период общие.\n\n"
            "Ограничения: параметры фиксированы; их "
            "неопределённость не учитывается. Интервалы для "
            "ненормального ущерба приближённые, интервалы "
            "сходимости точечные. Арифметика float64 и лимит "
            "событий могут ограничивать расчёт.\n\n"
            "Все встроенные примеры синтетические и "
            "демонстрационные. Они не получены из реальных "
            "исследований и не являются оценкой конкретной "
            "организации.\n\n"
            "GUI: до 1 000 000 итераций и 20 сценариев; max_events "
            "SDK = 10 000 000. Отмена прекращает отдельный процесс "
            "без частичного результата.\n\n"
            "Импорт CSV не восстанавливает вероятностную модель. "
            "CSV сохраняется вместе с JSON; перезапись требует "
            "подтверждения.\n\n"
            "Руководство: demo/README.md. Установка на Windows: "
            "docs/windows_demo.md."
        )
        label = ttk.Label(
            area.content, text=text, justify="left", wraplength=850
        )
        label.pack(anchor="nw", fill="both", expand=True)
        area.canvas.bind(
            "<Configure>",
            lambda event: (
                area._size_changed(event),
                label.configure(wraplength=max(250, event.width - 35)),
            ),
        )

    def _status_bar(self) -> None:
        frame = ttk.Frame(self.root, padding=(8, 4))
        frame.grid(row=2, column=0, sticky="ew")
        frame.columnconfigure(0, weight=1)
        source_label = ttk.Label(
            frame, textvariable=self.source, wraplength=600
        )
        source_label.grid(row=0, column=0, sticky="w")
        status_label = ttk.Label(
            frame, textvariable=self.status, wraplength=600
        )
        status_label.grid(row=1, column=0, sticky="w")
        self.progress = ttk.Progressbar(
            frame, mode="indeterminate", length=130
        )
        self.progress.grid(row=0, column=1, rowspan=2, padx=8)
        self.stop_button = ttk.Button(
            frame, text="Остановить", command=self.cancel
        )
        self.stop_button.grid(row=0, column=2, rowspan=2)

        def fit_status(event: tk.Event) -> None:
            width = max(
                150,
                event.width
                - self.progress.winfo_reqwidth()
                - self.stop_button.winfo_reqwidth()
                - 40,
            )
            source_label.configure(wraplength=width)
            status_label.configure(wraplength=width)

        frame.bind("<Configure>", fit_status)

    def _safe(self, callback: Callable[[], None]) -> None:
        try:
            callback()
        except (ValueError, TypeError, OSError, RuntimeError) as exc:
            self._show_error(user_error(exc))

    def _callback_error(
        self, kind: type, value: BaseException, traceback: Any
    ) -> None:
        self._show_error(f"{kind.__name__}: {value}")

    def _show_error(self, text: str) -> None:
        self.status.set("Ошибка: проверьте параметры или путь к файлу")
        messagebox.showerror("ThreatStats — ошибка", text, parent=self.root)

    def _form(self) -> dict[str, str]:
        return {key: variable.get() for key, variable in self.vars.items()}

    def _draft_changed(self, *args: Any) -> None:
        if self._suppress:
            return
        self._draft_dirty = True
        self._invalidate(True)
        self.status.set(
            "Сценарий изменён. Нажмите «Сохранить правки» или «Добавить»."
        )
        self._sync_controls()

    def _invalidate(self, drop_data: bool) -> None:
        if self._suppress or self._closed:
            return
        self.session.invalidate(drop_data=drop_data)
        self._clear_plot()
        self.statistics_tree.delete(*self.statistics_tree.get_children())
        self.risk_tree.delete(*self.risk_tree.get_children())
        self.overview.configure(text="Нет актуальных результатов")
        self.analytical_note.set("Параметры изменены; обновите расчёт")
        self.source.set(
            "Данные устарели"
            if self.session.data is None
            else "Выборка сохранена; оценки требуют пересчёта"
        )
        self.status.set("Параметры изменены")
        self._sync_controls()

    def _sync_controls(self) -> None:
        busy = self.session.busy
        for widget in self.inputs:
            widget.state(["disabled"] if busy else ["!disabled"])
        for button in self.result_buttons:
            button.state(
                ["disabled"]
                if busy or self.session.analysis is None
                else ["!disabled"]
            )
        for button in self.recalculate_buttons:
            button.state(
                ["disabled"]
                if busy or self.session.data is None
                else ["!disabled"]
            )
        self.save_plot_button.state(
            ["disabled"]
            if busy or self.figure is None or self.session.analysis is None
            else ["!disabled"]
        )
        if hasattr(self, "parameter_label"):
            self.parameter_label.configure(
                text=(
                    "Вероятность p"
                    if self.vars["event"].get() == "Бернулли"
                    else "Интенсивность λ"
                )
            )
            labels = {
                "Постоянный": ("Ущерб", "Не используется"),
                "Равномерный": ("Нижняя граница", "Верхняя граница"),
                "Логнормальный": ("μ для ln(ущерба)", "σ для ln(ущерба)"),
            }
            first, second = labels.get(
                self.vars["severity"].get(), ("Параметр", "Параметр")
            )
            self.first_label.configure(text=first)
            self.second_label.configure(text=second)
        self.second_entry.state(
            ["disabled"]
            if busy or self.vars["severity"].get() == "Постоянный"
            else ["!disabled"]
        )
        can_stop = busy and self.session.ticket.kind != "export"
        self.stop_button.state(["!disabled"] if can_stop else ["disabled"])

    def _refresh_scenarios(self) -> None:
        self.scenario_tree.delete(*self.scenario_tree.get_children())
        for i, scenario in enumerate(self.scenarios):
            self.scenario_tree.insert(
                "",
                "end",
                iid=str(i),
                values=(
                    scenario.name,
                    next(k for k, v in EVENTS.items() if v == scenario.event),
                    next(
                        k for k, v in LOSSES.items() if v == scenario.severity
                    ),
                ),
            )
        if self.scenarios:
            self.scenario_tree.selection_set("0")
            self._fill_scenario(0)
        else:
            self._draft_dirty = False

    def _fill_scenario(self, index: int) -> None:
        scenario = self.scenarios[index]
        previous, self._suppress = self._suppress, True
        for key, value in (
            ("name", scenario.name),
            (
                "event",
                next(k for k, v in EVENTS.items() if v == scenario.event),
            ),
            (
                "severity",
                next(k for k, v in LOSSES.items() if v == scenario.severity),
            ),
            ("parameter", repr(scenario.parameter)),
            ("first", repr(scenario.first)),
            ("second", repr(scenario.second)),
        ):
            self.vars[key].set(value)
        self._suppress = previous
        self._draft_dirty = False
        self._sync_controls()

    def _select_scenario(self, event: tk.Event) -> None:
        if not self.session.busy and self.scenario_tree.selection():
            self._fill_scenario(int(self.scenario_tree.selection()[0]))

    def add_scenario(self) -> None:
        """Добавить проверенный сценарий с уникальным названием."""
        if len(self.scenarios) >= 20:
            raise ValueError("В демонстрации допускается до 20 сценариев")
        form = self._form()
        scenario = scenario_from_form(form, form["currency"], form["period"])
        if any(s.name == scenario.name for s in self.scenarios):
            raise ValueError("Задайте отличающееся название нового сценария")
        self.scenarios.append(scenario)
        self._invalidate(True)
        self._refresh_scenarios()

    def edit_scenario(self) -> None:
        """Сохранить правки выбранной строки и отозвать результаты."""
        selection = self.scenario_tree.selection()
        if not selection:
            raise ValueError("Выберите сценарий в таблице")
        index = int(selection[0])
        form = self._form()
        scenario = scenario_from_form(form, form["currency"], form["period"])
        if any(
            s.name == scenario.name
            for i, s in enumerate(self.scenarios)
            if i != index
        ):
            raise ValueError("Названия сценариев должны различаться")
        self.scenarios[index] = scenario
        self._invalidate(True)
        self._refresh_scenarios()

    def delete_scenario(self) -> None:
        """Удалить выбранную угрозу из будущего эксперимента."""
        selection = self.scenario_tree.selection()
        if not selection:
            raise ValueError("Выберите сценарий в таблице")
        self.scenarios.pop(int(selection[0]))
        self._invalidate(True)
        self._refresh_scenarios()

    def load_preset(self) -> None:
        """Загрузить явно синтетический пример с его единицами."""
        if self.vars["preset"].get() not in PRESETS:
            raise ValueError("Выберите готовый сценарий")
        self.scenarios = list(PRESETS[self.vars["preset"].get()])
        self.vars["currency"].set("руб.")
        self.vars["period"].set("год")
        self._invalidate(True)
        self._refresh_scenarios()
        self.status.set("Загружен синтетический демонстрационный пример")

    def reset(self) -> None:
        """Сбросить форму и результаты к демонстрационным значениям."""
        if self.session.busy:
            self.cancel()
        self._suppress = True
        for key, value in dict(
            iterations="100000",
            seed="2026",
            currency="руб.",
            period="год",
            confidence="0.95",
            threshold="250000",
            column="loss",
            delimiter="Запятая",
            plot=PLOTS[0],
            preset="Несколько независимых угроз",
        ).items():
            self.vars[key].set(value)
        self.scenarios = list(PRESETS["Несколько независимых угроз"])
        self._suppress = False
        self._invalidate(True)
        self._refresh_scenarios()
        self.source.set("Нет актуальных данных")
        self.status.set("Готово. Параметры примеров синтетические.")

    def run(self) -> None:
        """Проверить настройки и начать фоновое моделирование."""
        if self._draft_dirty:
            raise ValueError(
                "Сначала сохраните правки сценария или добавьте его"
            )
        settings = settings_from_form(self._form(), tuple(self.scenarios))
        self._start(Request("simulate", (settings,)), "Моделирование…")

    def recalculate(self) -> None:
        """Обновить c/T по выборке без повторной генерации."""
        if self.session.data is None:
            raise ValueError("Нет актуальной выборки для пересчёта")
        level, limit = analysis_parameters(
            self.vars["confidence"].get(), self.vars["threshold"].get()
        )
        self._start(
            Request("analyze", (self.session.data, level, limit)),
            "Пересчёт оценок…",
        )

    def import_csv(self) -> None:
        """Выбрать файл и импортировать его без придумывания модели."""
        level, limit = analysis_parameters(
            self.vars["confidence"].get(), self.vars["threshold"].get()
        )
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Импорт CSV (UTF-8)",
            filetypes=[("CSV", "*.csv")],
        )
        if not path:
            return
        self._start(
            Request(
                "import",
                (
                    path,
                    self.vars["currency"].get(),
                    self.vars["period"].get(),
                    self.vars["column"].get(),
                    DELIMITERS[self.vars["delimiter"].get()],
                    level,
                    limit,
                ),
            ),
            "Импорт CSV…",
        )

    def plot(self) -> None:
        """Построить выбранный график по текущему снимку данных."""
        if self.session.analysis is None:
            raise ValueError("Сначала получите актуальные оценки")
        self._clear_plot()
        self._start(
            Request("plot", (self.session.analysis, self.vars["plot"].get())),
            "Подготовка графика…",
        )

    def _plot_changed(self) -> None:
        self._clear_plot()
        self._sync_controls()

    def export(self, kind: str) -> None:
        """Подтвердить путь/перезапись и отправить запись процессу."""
        if self.session.analysis is None:
            raise ValueError("Нельзя экспортировать устаревший результат")
        if kind == "png" and self.figure is None:
            raise ValueError("Сначала постройте выбранный график")
        extension = ".png" if kind == "png" else f".{kind}"
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Сохранение результатов",
            defaultextension=extension,
            filetypes=[(kind.upper(), f"*{extension}")],
            confirmoverwrite=False,
        )
        if not path:
            return
        destination = Path(path)
        targets = (
            (destination, destination.with_suffix(".json"))
            if kind == "csv"
            else (destination,)
        )
        existing = [p for p in targets if p.exists()]
        overwrite = False
        if existing:
            overwrite = messagebox.askyesno(
                "Подтверждение перезаписи",
                "Заменить существующие файлы?\n"
                + "\n".join(str(p) for p in existing),
                parent=self.root,
            )
            if not overwrite:
                return
        export_kind = self.vars["plot"].get() if kind == "png" else kind
        self._start(
            Request(
                "export",
                (self.session.analysis, export_kind, destination, overwrite),
            ),
            "Сохранение…",
        )

    def _start(self, request: Request, status: str) -> None:
        ticket = self.session.begin(request.kind)
        try:
            self.runner.start(request)
        except BaseException:
            self.session.cancel()
            raise
        self.status.set(status)
        self.progress.start(12)
        self._sync_controls()
        self._poll_id = self.root.after(50, lambda: self._poll(ticket))

    def _poll(self, ticket: Any) -> None:
        self._poll_id = None
        if self._closed:
            return
        outcome = self.runner.poll()
        if outcome is None:
            self._poll_id = self.root.after(50, lambda: self._poll(ticket))
            return
        success, value = outcome
        self.progress.stop()
        if self._closing_after_export:
            if not success:
                self._show_error(f"Ошибка сохранения при закрытии: {value}")
            self._finish_close()
            return
        if not success:
            self.session.finish(ticket, None) if ticket.kind in (
                "plot",
                "export",
            ) else self.session.cancel()
            self._sync_controls()
            self._show_error(f"Операция не выполнена.\n{value}")
            return
        if not self.session.finish(ticket, value):
            if ticket.kind == "plot":
                value.clear()
            self.status.set("Параметры изменились: результат задачи отброшен")
        elif ticket.kind == "plot":
            self._attach_figure(value)
            self.status.set("График построен")
        elif ticket.kind == "export":
            self.status.set("Файлы успешно сохранены")
        else:
            self._display(value)
            self.status.set(
                "Расчёт завершён"
                if ticket.kind != "import"
                else "CSV импортирован; исходная модель неизвестна"
            )
        self._sync_controls()

    def _display(self, analysis: Analysis) -> None:
        summary = analysis.summary
        self._clear_plot()
        interval = analysis.mean_interval
        mean_bounds = (
            "Недоступен: n < 2"
            if interval is None
            else (
                f"[{format_value(interval.lower)}; "
                f"{format_value(interval.upper)}]"
            )
        )
        statistics = [
            ("Размер выборки", summary.n),
            ("Среднее", summary.mean),
            ("Медиана", summary.median),
            ("Минимум", summary.minimum),
            ("Максимум", summary.maximum),
            (f"Дисперсия (ddof={summary.ddof})", summary.variance),
            ("Стандартное отклонение", summary.standard_deviation),
        ] + [(f"Квантиль {q:g}", v) for q, v in summary.quantiles]
        self.statistics_tree.delete(*self.statistics_tree.get_children())
        for label, value in statistics:
            self.statistics_tree.insert(
                "", "end", values=(label, format_value(value))
            )
        self.statistics_tree.insert(
            "",
            "end",
            values=(
                f"Интервал среднего (c={analysis.confidence:g})",
                mean_bounds,
            ),
        )
        self.risk_tree.delete(*self.risk_tree.get_children())
        relative = (
            "Не определена (E[L]=0)"
            if analysis.analytical == 0
            else "Недоступно"
            if analysis.relative_error is None
            else f"{analysis.relative_error:.6%}"
        )
        risk = [
            ("Аналитическое E[L]", format_value(analysis.analytical)),
            ("Эмпирическое среднее", format_value(summary.mean)),
            ("Абсолютная погрешность", format_value(analysis.absolute_error)),
            ("Относительная погрешность", relative),
            ("Порог T (строго L > T)", format_value(analysis.threshold)),
            (
                "Вероятность превышения",
                format_value(analysis.exceedance.estimate),
            ),
            ("Число превышений", format_value(analysis.exceedance.successes)),
            (
                f"Интервал Уилсона (c={analysis.confidence:g})",
                (
                    f"[{format_value(analysis.exceedance.lower)}; "
                    f"{format_value(analysis.exceedance.upper)}]"
                ),
            ),
        ]
        for label, value in risk:
            self.risk_tree.insert("", "end", values=(label, value))
        self.analytical_note.set(analysis.analytical_note)
        data = analysis.data
        currency, period = (
            (data.metadata.currency, data.metadata.period)
            if isinstance(data, sdk.SimulationResult)
            else (data.currency, data.period)
        )
        origin = (
            "Моделирование"
            if isinstance(data, sdk.SimulationResult)
            else "Импорт CSV — модель неизвестна"
        )
        self.source.set(
            f"{origin} | n={format_value(summary.n)} | {currency} за {period}"
        )
        self.overview.configure(
            text=(
                f"Среднее: {format_value(summary.mean)} "
                f"{currency} за {period}\n"
                f"Интервал: {mean_bounds}   |   "
                f"P(L > T) = {format_value(analysis.exceedance.estimate)}"
            )
        )

    def _cancel_canvas_timers(self) -> None:
        if self.canvas is not None:
            for name in ("_idle_draw_id", "_event_loop_id"):
                identifier = getattr(self.canvas, name, None)
                if identifier:
                    self.canvas.get_tk_widget().after_cancel(identifier)
                    setattr(self.canvas, name, None)

    def _attach_figure(self, figure: Figure) -> None:
        # Один Tk-canvas на весь срок жизни окна: без накопления root-bindings.
        if self.canvas is None:
            self.canvas = FigureCanvasTkAgg(figure, master=self.plot_host)
        else:
            self._cancel_canvas_timers()
            old = self.canvas.figure
            old.clear()
            old.set_canvas(None)
            self.canvas.figure = figure
            figure.set_canvas(self.canvas)
            widget = self.canvas.get_tk_widget()
            if widget.winfo_width() > 1 and widget.winfo_height() > 1:
                figure.set_size_inches(
                    widget.winfo_width() / figure.dpi,
                    widget.winfo_height() / figure.dpi,
                    forward=False,
                )
        self.figure = figure
        self.plot_hint.grid_remove()
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        self.canvas.draw()

    def _clear_plot(self) -> None:
        if self.canvas is not None and self.figure is not None:
            self._cancel_canvas_timers()
            self.figure.clear()
            self.figure.set_canvas(None)
            blank = Figure(figsize=(1, 1))
            self.canvas.figure = blank
            blank.set_canvas(self.canvas)
            self.canvas.get_tk_widget().grid_remove()
        self.figure = None
        if hasattr(self, "plot_hint"):
            self.plot_hint.grid()

    def cancel(self) -> None:
        """Прекратить прерываемую задачу; запись должна завершиться."""
        if (
            self.session.ticket is not None
            and self.session.ticket.kind == "export"
            and self.runner.process is not None
        ):
            self.status.set("Дождитесь завершения записи файлов")
            return
        if self._poll_id is not None:
            self.root.after_cancel(self._poll_id)
            self._poll_id = None
        self.runner.close()
        self.session.cancel()
        self.progress.stop()
        self.status.set(
            "Операция остановлена; частичный результат не используется"
        )
        self._sync_controls()

    def close(self) -> None:
        """Отменить CPU-задачу; начатую запись завершить до закрытия окна."""
        if self._closed or self._closing_after_export:
            return
        if self.session.busy and self.session.ticket.kind == "export":
            self._closing_after_export = True
            self.status.set("Завершаем запись файлов перед закрытием…")
            return
        self._finish_close()

    def _finish_close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.cancel()
        self._clear_plot()
        if self.canvas is not None:
            self._cancel_canvas_timers()
            self.canvas.get_tk_widget().destroy()
            self.canvas.figure.clear()
            self.canvas.figure.set_canvas(None)
            self.canvas = None
        self.session.close()
        self.root.destroy()


def main() -> int:
    """Запустить настольное приложение с системным DPI Windows."""
    if sys.platform == "win32":
        import ctypes

        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass  # Tk использует доступное системное масштабирование.
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(
            f"Не удалось открыть окно Tkinter: {exc}. "
            "Проверьте наличие графического дисплея.",
            file=sys.stderr,
        )
        return 1
    try:
        Application(root)
    except RuntimeError as exc:
        root.destroy()
        print(str(exc), file=sys.stderr)
        return 1
    root.mainloop()
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
