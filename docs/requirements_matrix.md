# Матрица соответствия требованиям

Версия0.1.0, аудит этапа6. «Авто» — тесты Codex/Linux и/или CI, «Владелец» —
отдельно предоставленные результаты Windows10/Python3.12.10. Наличие кода
workflow не используется как доказательство успешного CI.

| Код / требование | Реализация | Подтверждение | Ограничение |
| --- | --- | --- | --- |
| F1 Описательная статистика | statistics.describe и отдельные функции | Авто: tests/test_statistics.py, серия1 | float64, ddof0/1; n>ddof |
| F2 Интервалы | mean_confidence_interval, proportion_confidence_interval | Авто: test_statistics.py; серия3,132000 интервалов; Владелец №6 | Student приближён вне нормальности; Wilson дискретен |
| F3 Модели | BernoulliThreat, PoissonThreat,3 Loss | Авто: test_models.py, test_simulation.py; серия1; Владелец №4 | Только независимые сценарии |
| F4 Monte Carlo | simulate, блоки65536, SimulationResult | Авто: test_simulation.py; серии1/2; Владелец №4/12 | Явный max_events, без усечения |
| F5 Ожидание | analytical_expected_loss, expected_loss | Авто: test_risk.py; независимые moments в benchmarks; практический повтор; Владелец №7 | Условно относительно модели |
| F6 Строгое превышение | exceedance_probability | Авто: test_risk.py, test_visualization.py; серия4; Владелец №7 | Равенство порогу исключается |
| F7 Графики | plot_distribution/ecdf/convergence/exceedance | Авто: test_visualization.py, demo/test_gui.py; реальные PNG; Владелец №8 | ECDF/превышение сортируют выборку; полосы ДИ точечные |
| F8 CSV | load_csv | Авто: test_io.py, demo/test_gui.py; Владелец №11 | UTF-8, явные единицы, модель не восстанавливается |
| F9 Экспорт | export_csv/json/png, staging | Авто: test_io.py (round-trip, ошибки, гонки), GUI smoke; Владелец №11 | CSV+JSON не crash-транзакция; нужны hard links без замены |
| F10 Seed | Локальный PCG64, metadata | Авто: test_simulation.py (глобальный RNG не меняется),150 разных потоков серии2; практический повтор | Зависимость от алгоритма/версий/порядка сценариев |
| F11 Валидация | validation, модели, формы | Авто: test_validation.py, test_models.py, demo/test_logic.py; Владелец №13 и6 дополнительных ошибочных вводов | Переполнение приводит к явной ошибке |
| F12 API и независимость GUI | __all__, demo использует API | Авто: test_import.py, чистый wheel вне исходников; Владелец №1/2 | Demo поставляется в checkout/sdist, не wheel SDK |
| GUI5 вкладок | Tkinter/ttk Notebook | Авто:14 GUI smoke-тестов; Владелец №2–10 | Без сторонних GUI-библиотек |
| GUI состояние/отмена/ресурсы | Session, JobRunner spawn, один canvas | Авто: test_state_jobs.py, test_gui.py; Владелец №9/12 | Экспорт завершается перед закрытием |
| GUI индикатор | progress.start/stop | Авто: test_progress_returns_to_zero_after_success_error_and_cancel | Проверены успех, ошибка worker и отмена; дизайн сохранён |
| Кириллица/масштаб | Системные шрифты/DPI, прокрутка | Владелец №3/14; Codex Linux Tk8.6/Xvfb, Tk scale probes этапа5 | Конкретные DPI Windows не предоставлены |
| Windows/Linux | Python3.12, CI matrix | PR5 CI run50866381064: оба jobs success; этап6 CI оценивается по PR6 | Codex не выполнял нативное ручное Windows-тестирование |
| Установка/сборка | setuptools/build, py.typed | Авто:565 тестов, отдельный wheel venv, pip check | Лицензия ещё не выбрана; PyPI не публиковался |
| Исследования | benchmarks.experiments/report | Полный режим:30 повторов сходимости,1000 покрытия,10 timing + прогрев | Облачные время/RSS не универсальны |

Все12 функциональных требований реализованы в оговорённых границах.
Математические ограничения не считаются отсутствующей функцией, но должны
сопровождать выводы пользователя. Блокирующих ошибок в проверенном объёме
не обнаружено. Лицензирование остаётся условием публичного распространения.
Подробный источник ручной приёмки: [windows_acceptance.md](windows_acceptance.md).
