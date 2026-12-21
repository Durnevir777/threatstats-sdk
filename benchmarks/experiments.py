"""Пять исследований SDK. Все параметры угроз синтетические.

Запуск: python -m benchmarks.experiments --mode full --output outputs/study.
--resume продолжает завершённые серии; незавершённая серия запускается заново.
Выборки не сохраняются. Сырые оценки/измерения и seed записываются в CSV.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import tracemalloc
from typing import Any
import csv

import numpy as np
import scipy
from scipy.stats import beta
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import matplotlib

import threatstats as sdk
from demo.logic import PRESETS

SIZES = (100, 1000, 10000, 100000, 1000000)
COLORS = ("#536C7B", "#8798A3", "#41474D", "#ADB7BE")
LABELS = {
    "bernoulli_constant": "Бернулли\nпостоянный",
    "poisson_constant": "Пуассон\nпостоянный",
    "bernoulli_uniform": "Бернулли\nравномерный",
    "poisson_uniform": "Пуассон\nравномерный",
    "bernoulli_lognormal": "Бернулли\nлогнормальный",
    "poisson_lognormal": "Пуассон\nлогнормальный",
    "independent_sum": "Независимая\nсумма",
    "normal": "Нормальное",
    "exponential": "Экспоненциальное",
    "bernoulli": "Бернулли",
    "rare_loss": "Редкий ущерб",
    "constant": "Постоянный",
    "uniform": "Равномерный",
    "lognormal": "Логнормальный",
    "generation": "Генерация",
    "statistics": "Статистика",
    "risk": "Риск",
    "distribution": "Гистограмма",
    "ecdf": "ЭФР",
    "convergence": "Сходимость",
    "exceedance": "Превышение",
    "histogram": "Гистограмма",
    "student_t": "Стьюдент",
    "wilson": "Уилсон",
}
ROOT_SEED = 2026
OPERATIONS = (
    "generation",
    "statistics",
    "risk",
    "distribution",
    "ecdf",
    "convergence",
    "exceedance",
)


def write_json(path: Path, value: Any) -> None:
    """UTF-8 JSON, без невалидных NaN/Infinity."""
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Сохранить оценки без округления float, UTF-8 с заголовком."""
    if not rows:
        raise ValueError("Нет строк для сохранения")
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def seed_for(experiment: int, case: int, n: int, repeat: int) -> int:
    """Детерминированные отдельные потоки SeedSequence → PCG64."""
    sequence = np.random.SeedSequence([ROOT_SEED, experiment, case, n, repeat])
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def rng_for(seed: int) -> np.random.Generator:
    """Локальный PCG64; глобальный RNG не затрагивается."""
    return np.random.Generator(np.random.PCG64(seed))


def models() -> dict[str, tuple[Any, ...]]:
    """Набор явных моделей для проверки обеих частот и всех тяжестей."""
    b, p = sdk.BernoulliThreat, sdk.PoissonThreat
    c, u, lognormal = (
        sdk.ConstantLoss(1000),
        sdk.UniformLoss(0, 2000),
        (sdk.LognormalLoss(math.log(1000) - 0.5, 1)),
    )
    result = {
        "bernoulli_constant": (b(0.2, c, "руб.", "год"),),
        "poisson_constant": (p(2, c, "руб.", "год"),),
        "bernoulli_uniform": (b(0.2, u, "руб.", "год"),),
        "poisson_uniform": (p(2, u, "руб.", "год"),),
        "bernoulli_lognormal": (b(0.2, lognormal, "руб.", "год"),),
        "poisson_lognormal": (p(2, lognormal, "руб.", "год"),),
    }
    result["independent_sum"] = (
        result["bernoulli_lognormal"][0],
        result["poisson_uniform"][0],
    )
    return result


def moments(model: tuple[Any, ...]) -> tuple[float, float]:
    """Независимые от расчётных функций SDK формулы E[L] и Var(L).

    Bernoulli: p Var(X)+p(1-p)E[X]^2; Poisson: λ E[X²].
    Для независимой суммы складываются средние и дисперсии.
    """
    total_mean, total_variance = 0.0, 0.0
    for threat in model:
        loss = threat.loss
        if isinstance(loss, sdk.ConstantLoss):
            mean, variance = loss.amount, 0.0
        elif isinstance(loss, sdk.UniformLoss):
            mean = (loss.low + loss.high) / 2
            variance = (loss.high - loss.low) ** 2 / 12
        else:
            mean = math.exp(loss.mu + loss.sigma**2 / 2)
            variance = math.expm1(loss.sigma**2) * mean**2
        if isinstance(threat, sdk.BernoulliThreat):
            rate = threat.probability
            total_variance += rate * variance + rate * (1 - rate) * mean**2
        else:
            rate = threat.rate
            total_variance += rate * (variance + mean**2)
        total_mean += rate * mean
    return total_mean, total_variance


def coverage_uncertainty(k: int, n: int) -> dict[str, float]:
    """MC standard error и независимый точный интервал Clopper–Pearson95%."""
    p = k / n
    return {
        "coverage": p,
        "mc_se": math.sqrt(p * (1 - p) / n),
        "mc_lower": 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1)),
        "mc_upper": 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k)),
    }


def figure(title: str, xlabel: str, ylabel: str) -> tuple[Figure, Any]:
    """Светлый академический график с кириллицей и сеткой."""
    fig = Figure(figsize=(9, 5), layout="constrained", facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(alpha=0.25, color="#8798A3")
    ax.set_axisbelow(True)
    return fig, ax


def save_figure(fig: Figure, path: Path) -> None:
    """PNG300dpi и освобождение Figure; без pyplot/окон."""
    fig.savefig(path, dpi=300)
    fig.clear()


def mathematical(output: Path, full: bool) -> None:
    """Серия1: независимые аналитические моменты и выборочные оценки."""
    rows = []
    n = 1_000_000 if full else 10000
    parameters = {}
    for i, (name, model) in enumerate(models().items()):
        seed = seed_for(1, i, n, 0)
        data = sdk.simulate(model, n, seed=seed)
        theory, theory_var = moments(model)
        summary = sdk.describe(data.losses)
        ci = sdk.expected_loss(data)
        rows.append(
            dict(
                case=name,
                n=n,
                seed=seed,
                analytical_mean=theory,
                empirical_mean=summary.mean,
                analytical_variance=theory_var,
                empirical_variance=summary.variance,
                absolute_error=abs(summary.mean - theory),
                relative_error=abs(summary.mean - theory) / theory,
                variance_relative_error=abs(summary.variance - theory_var)
                / theory_var,
                ci_lower=ci.lower,
                ci_upper=ci.upper,
                covered=ci.lower <= theory <= ci.upper,
                sdk_analytical_mean=sdk.analytical_expected_loss(model),
            )
        )
        parameters[name] = [asdict(item) for item in model]
    write_csv(output / "raw.csv", rows)
    write_csv(output / "summary.csv", rows)
    write_json(output / "models.json", parameters)
    fig, ax = figure(
        "Проверка математического ожидания", "Сценарий", "Ущерб, руб. за год"
    )
    x = np.arange(len(rows))
    ax.errorbar(
        x,
        [r["empirical_mean"] for r in rows],
        yerr=[(r["ci_upper"] - r["ci_lower"]) / 2 for r in rows],
        fmt="o",
        color=COLORS[0],
        label="Оценка и 95% ДИ",
    )
    ax.scatter(
        x,
        [r["analytical_mean"] for r in rows],
        marker="x",
        color=COLORS[2],
        label="Независимый эталон",
    )
    ax.set_xticks(x, [LABELS[r["case"]] for r in rows], rotation=0)
    ax.tick_params(axis="x", labelsize=8)
    ax.legend()
    save_figure(fig, output / "means.png")


def convergence(output: Path, full: bool) -> None:
    """Серия2: независимые повторения для каждого n, MAE/RMSE и ДИ."""
    sizes = SIZES if full else SIZES[:3]
    repeats = 30 if full else 3
    model = models()["poisson_uniform"]
    truth, variance = moments(model)
    write_json(output / "models.json", [asdict(m) for m in model])
    raw, summary = [], []
    for n in sizes:
        subset = []
        for rep in range(repeats):
            seed = seed_for(2, 0, n, rep)
            data = sdk.simulate(model, n, seed=seed)
            ci = sdk.expected_loss(data)
            row = dict(
                n=n,
                repeat=rep,
                seed=seed,
                estimate=ci.estimate,
                error=ci.estimate - truth,
                width=ci.upper - ci.lower,
                ci_lower=ci.lower,
                ci_upper=ci.upper,
            )
            subset.append(row)
            raw.append(row)
        errors = np.array([r["error"] for r in subset])
        summary.append(
            dict(
                n=n,
                repeats=repeats,
                analytical_mean=truth,
                mae=float(np.mean(np.abs(errors))),
                rmse=float(np.sqrt(np.mean(errors**2))),
                mean_width=float(np.mean([r["width"] for r in subset])),
                estimate_sd=float(np.std(errors, ddof=1)),
                estimate_min=min(r["estimate"] for r in subset),
                estimate_max=max(r["estimate"] for r in subset),
                mean_relative_error=float(np.mean(np.abs(errors)) / truth),
                theoretical_se=math.sqrt(variance / n),
            )
        )
    write_csv(output / "raw.csv", raw)
    write_csv(output / "summary.csv", summary)
    slope = float(
        np.polyfit(np.log(sizes), np.log([r["rmse"] for r in summary]), 1)[0]
    )
    write_json(
        output / "fit.json", {"log_rmse_slope": slope, "repeats": repeats}
    )
    for log_scale in (False, True):
        fig, ax = figure(
            "Ошибка Monte Carlo",
            "Число периодов n",
            "Ошибка среднего, руб. за год",
        )
        for key, label, marker, color in (
            ("mae", "MAE", "o", COLORS[0]),
            ("rmse", "RMSE", "s", COLORS[2]),
            ("theoretical_se", "√(Var(L)/n)", "^", COLORS[1]),
        ):
            ax.plot(
                sizes,
                [r[key] for r in summary],
                marker=marker,
                label=label,
                color=color,
            )
        if log_scale:
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.legend()
        save_figure(
            fig, output / ("error_log.png" if log_scale else "error.png")
        )


def intervals(output: Path, full: bool) -> None:
    """Серия3: покрытие Стьюдента/Уилсона; общие выборки для трёх c."""
    repeats = 1000 if full else 50
    sizes = (10, 30, 100, 1000) if full else (10, 100)
    levels = (0.9, 0.95, 0.99)
    cases = ("normal", "exponential", "bernoulli", "rare_loss")
    raw, summary = [], []
    for case_id, case in enumerate(cases):
        truth = (0.0, 1.0, 0.3, 1.0)[case_id]
        for n in sizes:
            buckets = {c: [] for c in levels}
            for rep in range(repeats):
                seed = seed_for(3, case_id, n, rep)
                rng = rng_for(seed)
                if case == "normal":
                    data = rng.normal(size=n)
                elif case == "exponential":
                    data = rng.exponential(size=n)
                elif case == "bernoulli":
                    data = rng.binomial(1, 0.3, n).astype(float)
                else:
                    data = 100.0 * rng.binomial(1, 0.01, n)
                for c in levels:
                    ci = sdk.mean_confidence_interval(data, confidence=c)
                    row = dict(
                        method="student_t",
                        case=case,
                        truth=truth,
                        n=n,
                        repeat=rep,
                        seed=seed,
                        confidence=c,
                        lower=ci.lower,
                        upper=ci.upper,
                        width=ci.upper - ci.lower,
                        covered=ci.lower <= truth <= ci.upper,
                    )
                    raw.append(row)
                    buckets[c].append(row)
            for c, rows in buckets.items():
                summary.append(interval_summary(rows, repeats))
    probabilities = (0.0, 0.001, 0.01, 0.5, 0.99, 0.999, 1.0)
    for case_id, probability in enumerate(probabilities, 10):
        for n in sizes:
            buckets = {c: [] for c in levels}
            for rep in range(repeats):
                seed = seed_for(3, case_id, n, rep)
                successes = int(rng_for(seed).binomial(n, probability))
                for c in levels:
                    ci = sdk.proportion_confidence_interval(
                        successes, n, confidence=c
                    )
                    row = dict(
                        method="wilson",
                        case=f"p={probability}",
                        truth=probability,
                        n=n,
                        repeat=rep,
                        seed=seed,
                        confidence=c,
                        lower=ci.lower,
                        upper=ci.upper,
                        width=ci.upper - ci.lower,
                        covered=ci.lower <= probability <= ci.upper,
                    )
                    raw.append(row)
                    buckets[c].append(row)
            for c, rows in buckets.items():
                summary.append(interval_summary(rows, repeats))
    write_csv(output / "raw.csv", raw)
    write_csv(output / "summary.csv", summary)
    write_json(
        output / "models.json",
        dict(
            normal="Normal(0,1)",
            exponential="Exp(scale=1)",
            bernoulli="Bernoulli(.3)",
            rare_loss="100*Bernoulli(.01)",
            wilson_probabilities=probabilities,
            sizes=sizes,
            levels=levels,
            repeats=repeats,
            uncertainty="Clopper-Pearson95%; binomial MC SE",
            coupling="Для каждого повтора три c используют одну выборку",
        ),
    )
    for method in ("student_t", "wilson"):
        fig, ax = figure(
            f"Частота покрытия: {LABELS[method]}, c=0.95",
            "Размер выборки n",
            "Частота покрытия",
        )
        selected = [
            r
            for r in summary
            if r["method"] == method and r["confidence"] == 0.95
        ]
        for i, case in enumerate(dict.fromkeys(r["case"] for r in selected)):
            rows = [r for r in selected if r["case"] == case]
            y = np.array([r["coverage"] for r in rows])
            ax.errorbar(
                [r["n"] for r in rows],
                y,
                yerr=[
                    y - [r["mc_lower"] for r in rows],
                    [r["mc_upper"] for r in rows] - y,
                ],
                label=LABELS.get(case, case),
                color=COLORS[i % 4],
                marker=("o", "s", "^", "x")[i % 4],
                linestyle="--" if i >= 4 else "-",
            )
        ax.axhline(0.95, color="black", linestyle=":", label="Номинал 95%")
        ax.set_xscale("log")
        ax.set_ylim(-0.02, 1.05)
        ax.legend(fontsize=8, ncols=2)
        save_figure(fig, output / f"{method}_coverage.png")


def interval_summary(
    rows: list[dict[str, Any]], repeats: int
) -> dict[str, Any]:
    """Сводка покрытия и его биномиальной неопределённости."""
    first = rows[0]
    return dict(
        method=first["method"],
        case=first["case"],
        truth=first["truth"],
        n=first["n"],
        confidence=first["confidence"],
        repeats=repeats,
        **coverage_uncertainty(sum(r["covered"] for r in rows), repeats),
        mean_width=float(np.mean([r["width"] for r in rows])),
    )


def tails(output: Path, full: bool) -> None:
    """Серия4: одинаковое E[X], одинаковая модель события, разные хвосты."""
    n = 1_000_000 if full else 10000
    severity = {
        "constant": sdk.ConstantLoss(1000),
        "uniform": sdk.UniformLoss(0, 2000),
        "lognormal": sdk.LognormalLoss(math.log(1000) - 1.5**2 / 2, 1.5),
    }
    thresholds = (500, 1000, 5000, 10000)
    rows, exceedances, samples, parameters = [], [], {}, {}
    for i, (name, loss) in enumerate(severity.items()):
        model = sdk.BernoulliThreat(0.25, loss, "руб.", "год")
        seed = seed_for(4, i, n, 0)
        data = sdk.simulate(model, n, seed=seed)
        samples[name] = data.losses
        parameters[name] = asdict(model)
        s = sdk.describe(data.losses, quantiles=(0.9, 0.95, 0.99))
        truth, variance = moments((model,))
        rows.append(
            dict(
                case=name,
                n=n,
                seed=seed,
                analytical_mean=truth,
                analytical_variance=variance,
                mean=s.mean,
                variance=s.variance,
                sd=s.standard_deviation,
                median=s.median,
                q90=s.quantiles[0][1],
                q95=s.quantiles[1][1],
                q99=s.quantiles[2][1],
                maximum=s.maximum,
            )
        )
        for limit in thresholds:
            ci = sdk.exceedance_probability(data, limit)
            exceedances.append(
                dict(
                    case=name,
                    n=n,
                    seed=seed,
                    threshold=limit,
                    successes=ci.successes,
                    probability=ci.estimate,
                    lower=ci.lower,
                    upper=ci.upper,
                )
            )
    write_csv(output / "raw.csv", rows)
    write_csv(output / "summary.csv", rows)
    write_csv(output / "thresholds.csv", exceedances)
    write_json(
        output / "models.json", dict(models=parameters, thresholds=thresholds)
    )
    maximum = max(float(x.max()) for x in samples.values())
    edges = np.r_[0, np.geomspace(1, max(2, maximum), 80)]
    for kind in ("histogram", "ecdf", "exceedance"):
        fig, ax = figure(
            f"Распределения ущерба: {LABELS[kind]}",
            "Ущерб/порог, руб. за год (symlog)",
            "Доля в интервале" if kind == "histogram" else "Вероятность",
        )
        for i, (name, values) in enumerate(samples.items()):
            if kind == "histogram":
                counts, _ = np.histogram(values, edges)
                ax.stairs(
                    counts / n,
                    edges,
                    label=LABELS[name],
                    color=COLORS[i],
                    linestyle=("-", "--", ":")[i],
                )
            else:
                x = np.unique(np.r_[0.0, values])
                y = np.searchsorted(np.sort(values), x, side="right") / n
                if kind == "exceedance":
                    y = 1 - y
                else:
                    x, y = np.r_[0.0, x], np.r_[0.0, y]
                ax.step(
                    x,
                    y,
                    where="post",
                    label=LABELS[name],
                    color=COLORS[i],
                    linestyle=("-", "--", ":")[i],
                )
        if kind != "histogram":
            ax.set_ylim(0, 1.03)
        ax.set_xscale("symlog", linthresh=100)
        ax.set_xlim(0, maximum * 1.05)
        ax.legend()
        save_figure(fig, output / f"{kind}.png")


def workload(operation: str, n: int, seed: int, data: Any) -> Any:
    """Измеряемая операция; графики включают Agg.draw, без PNG-кодирования."""
    if operation == "generation":
        return sdk.simulate(models()["poisson_uniform"], n, seed=seed)
    if operation == "statistics":
        return sdk.describe(data.losses)
    if operation == "risk":
        return (
            sdk.expected_loss(data),
            sdk.exceedance_probability(data, 2500),
        )
    function = {
        "distribution": sdk.plot_distribution,
        "ecdf": sdk.plot_ecdf,
        "convergence": sdk.plot_convergence,
        "exceedance": sdk.plot_exceedance,
    }[operation]
    result = function(data)
    result.canvas.draw()
    return result


def release(value: Any) -> None:
    """Освободить фигуру вне измерения времени, без накопления ресурсов."""
    if isinstance(value, Figure):
        value.clear()
        value.set_canvas(None)


def rss() -> tuple[int | None, int | None, str]:
    """Текущий RSS и абсолютный процессный high-water RSS, если доступны."""
    if sys.platform.startswith("linux"):
        status = dict(
            line.split(":", 1)
            for line in Path("/proc/self/status").read_text().splitlines()
        )
        current = int(status["VmRSS"].split()[0]) * 1024
        peak = int(status["VmHWM"].split()[0]) * 1024
        return current, peak, "Linux /proc/self/status VmRSS/VmHWM; bytes"
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
            ] + [
                (name, ctypes.c_size_t)
                for name in (
                    "PeakWorkingSetSize",
                    "WorkingSetSize",
                    "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage",
                    "PagefileUsage",
                    "PeakPagefileUsage",
                )
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(Counters),
            wintypes.DWORD,
        ]
        ok = psapi.GetProcessMemoryInfo(
            kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        )
        if ok:
            return (
                counters.WorkingSetSize,
                counters.PeakWorkingSetSize,
                "Windows WorkingSet/PeakWorkingSet; bytes",
            )
    return None, None, "RSS недоступен"


def memory_worker(operation: str, n: int, seed: int) -> dict[str, Any]:
    """Отдельный процесс на конфигурацию; tracemalloc вне timing-цикла."""
    data = (
        None
        if operation == "generation"
        else workload("generation", n, seed, None)
    )
    gc.collect()
    baseline, _, source = rss()
    tracemalloc.start()
    result = workload(operation, n, seed, data)
    _, peak = tracemalloc.get_traced_memory()
    current, high, _ = rss()
    tracemalloc.stop()
    release(result)
    return dict(
        operation=operation,
        n=n,
        seed=seed,
        array_bytes=n * 8,
        tracemalloc_peak_bytes=peak,
        rss_before_bytes=baseline,
        rss_after_bytes=current,
        rss_peak_bytes=high,
        rss_source=source,
    )


def performance(output: Path, full: bool) -> None:
    """Серия5: прогрев, медиана/IQR времени; отдельные процессы памяти."""
    sizes = SIZES if full else SIZES[:3]
    repeats = 10 if full else 2
    raw, summary, memory = [], [], []
    write_json(
        output / "models.json",
        {
            "models": [asdict(m) for m in models()["poisson_uniform"]],
            "risk_threshold": 2500,
            "plot_dpi": "Agg.draw default100",
            "timing": "perf_counter_ns; GC вне интервала; PNG не включён",
            "memory": "один отдельный процесс/операцию/n; без повторов",
        },
    )
    for n in sizes:
        data = workload("generation", n, seed_for(5, 0, n, 0), None)
        for case_id, operation in enumerate(OPERATIONS):
            warm = workload(operation, n, seed_for(5, case_id, n, 99), data)
            release(warm)
            del warm
            times = []
            for rep in range(repeats):
                seed = seed_for(5, case_id, n, rep + 1)
                gc.collect()
                start = time.perf_counter_ns()
                value = workload(operation, n, seed, data)
                elapsed = (time.perf_counter_ns() - start) / 1e9
                release(value)
                del value
                times.append(elapsed)
                raw.append(
                    dict(
                        n=n,
                        operation=operation,
                        repeat=rep,
                        seed=(
                            seed
                            if operation == "generation"
                            else seed_for(5, 0, n, 0)
                        ),
                        seconds=elapsed,
                    )
                )
                write_csv(output / "raw.csv", raw)
            q25, med, q75 = np.quantile(times, [0.25, 0.5, 0.75])
            summary.append(
                dict(
                    n=n,
                    operation=operation,
                    repeats=repeats,
                    median_seconds=float(med),
                    q25_seconds=float(q25),
                    q75_seconds=float(q75),
                    iqr_seconds=float(q75 - q25),
                )
            )
            seed = seed_for(5, case_id, n, 100)
            command = [
                sys.executable,
                "-m",
                "benchmarks.experiments",
                "--memory-worker",
                operation,
                "--n",
                str(n),
                "--seed",
                str(seed),
            ]
            response = subprocess.run(
                command,
                text=True,
                encoding="utf-8",
                capture_output=True,
                check=True,
            )
            memory.append(json.loads(response.stdout))
            write_csv(output / "memory.csv", memory)
            print(f"  performance n={n} {operation}: {med:.6f}s", flush=True)
    write_csv(output / "summary.csv", summary)
    performance_figures(output, summary, memory)


def performance_figures(
    output: Path, summary: list[dict[str, Any]], memory: list[dict[str, Any]]
) -> None:
    """Перерисовать сводные графики по сохранённым измерениям."""
    for kind in ("time", "memory"):
        fig, ax = figure(
            "Производительность" if kind == "time" else "Память",
            "Число периодов n",
            "Медиана времени, с" if kind == "time" else "МиБ",
        )
        for i, operation in enumerate(OPERATIONS):
            rows = [
                r
                for r in (summary if kind == "time" else memory)
                if r["operation"] == operation
            ]
            ax.plot(
                [r["n"] for r in rows],
                [
                    r["median_seconds"]
                    if kind == "time"
                    else r["tracemalloc_peak_bytes"] / 2**20
                    for r in rows
                ],
                color=COLORS[i % 4],
                marker=("o", "s")[i % 2],
                linestyle="--" if i >= 4 else "-",
                label=LABELS[operation],
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.legend(fontsize=8, ncols=2)
        save_figure(fig, output / f"{kind}.png")

    fig, ax = figure(
        "Абсолютный RSS и размер массива",
        "Число периодов n",
        "МиБ (RSS включает трассировку)",
    )
    for i, operation in enumerate(OPERATIONS):
        rows = [r for r in memory if r["operation"] == operation]
        if all(r["rss_peak_bytes"] is not None for r in rows):
            ax.plot(
                [r["n"] for r in rows],
                [r["rss_peak_bytes"] / 2**20 for r in rows],
                color=COLORS[i % 4],
                marker=("o", "s")[i % 2],
                linestyle="--" if i >= 4 else "-",
                label=LABELS[operation],
            )
    sizes = sorted({r["n"] for r in memory})
    ax.plot(
        sizes,
        [n * 8 / 2**20 for n in sizes],
        color="black",
        linestyle=":",
        label="Конечный массив8n байт",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(fontsize=8, ncols=2)
    save_figure(fig, output / "rss.png")


def practical(output: Path) -> None:
    """Воспроизвести синтетический портфель владельца, не подгоняя числа."""
    scenarios = PRESETS["Несколько независимых угроз"]
    model = tuple(s.model("руб.", "год") for s in scenarios)
    result = sdk.simulate(model, 100000, seed=2026)
    stats = sdk.describe(result.losses)
    mean_ci = sdk.expected_loss(result)
    risk = sdk.exceedance_probability(result, 250000)
    analytical = moments(model)[0]
    measured = dict(
        analytical_mean=analytical,
        mean=stats.mean,
        median=stats.median,
        minimum=stats.minimum,
        maximum=stats.maximum,
        variance=stats.variance,
        sd=stats.standard_deviation,
        q25=stats.quantiles[0][1],
        q50=stats.quantiles[1][1],
        q75=stats.quantiles[2][1],
        absolute_error=abs(stats.mean - analytical),
        relative_error_percent=100 * abs(stats.mean - analytical) / analytical,
        mean_lower=mean_ci.lower,
        mean_upper=mean_ci.upper,
        probability=risk.estimate,
        successes=risk.successes,
        wilson_lower=risk.lower,
        wilson_upper=risk.upper,
    )
    # Точность предоставленного интерфейсом представления, не допуск SDK.
    supplied = [
        ("analytical_mean", 389709.71, 0.005),
        ("mean", 389026.89, 0.005),
        ("median", 281042.31, 0.005),
        ("minimum", 0.0, 0.0),
        ("maximum", 13429681.0, 0.5),
        ("variance", 2.3020228e11, 5000.0),
        ("sd", 479794.0, 0.5),
        ("q25", 168860.5, 0.05),
        ("q50", 281042.31, 0.005),
        ("q75", 432254.39, 0.005),
        ("absolute_error", 682.81109, 0.000005),
        ("relative_error_percent", 0.175210, 0.0000005),
        ("mean_lower", 386053.12, 0.005),
        ("mean_upper", 392000.67, 0.005),
        ("probability", 0.56752, 0.000005),
        ("successes", 56752.0, 0.0),
        ("wilson_lower", 0.56444688, 0.000000005),
        ("wilson_upper", 0.57058794, 0.000000005),
    ]
    rows = [
        dict(
            metric=key,
            owner_value=owner,
            reproduced=measured[key],
            difference=measured[key] - owner,
            display_half_unit=tol,
            within_display_rounding=abs(measured[key] - owner) <= tol,
        )
        for key, owner, tol in supplied
    ]
    write_csv(output / "comparison.csv", rows)
    write_json(output / "metadata.json", asdict(result.metadata))
    write_json(
        output / "statistics.json",
        dict(
            summary=asdict(stats), mean_ci=asdict(mean_ci), risk=asdict(risk)
        ),
    )


def environment() -> dict[str, Any]:
    """Доступные факты об ОС/CPU/RAM/лимитах контейнера, без hostname/PII."""
    info = dict(
        python=platform.python_version(),
        os=platform.platform(),
        architecture=platform.machine(),
        cpu=platform.processor(),
        visible_cpus=os.cpu_count(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        matplotlib=matplotlib.__version__,
        sdk=sdk.__version__,
    )
    if sys.platform.startswith("linux"):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["cpu"] = line.split(":", 1)[1].strip()
                break
        info["meminfo"] = [
            line
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith(("MemTotal:", "MemAvailable:"))
        ]
        for name in ("memory.max", "cpu.max"):
            path = Path("/sys/fs/cgroup") / name
            if path.exists():
                info[name] = path.read_text().strip()
    return info


def main() -> None:
    """CLI полного/быстрого режима и возобновления завершённых серий."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--output", type=Path, default=Path("outputs/study"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--experiments", default="practical,1,2,3,4,5")
    parser.add_argument("--memory-worker", choices=OPERATIONS)
    parser.add_argument("--memory-only", action="store_true")
    parser.add_argument("--n", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.memory_worker:
        print(json.dumps(memory_worker(args.memory_worker, args.n, args.seed)))
        return
    output = args.output
    if output.exists() and any(output.iterdir()) and not args.resume:
        parser.error("Непустой output: используйте другой путь или --resume")
    output.mkdir(parents=True, exist_ok=True)
    meta_path = output / "metadata.json"
    if meta_path.exists():
        previous = json.loads(meta_path.read_text(encoding="utf-8"))
        keys = (
            "python",
            "numpy",
            "scipy",
            "matplotlib",
            "sdk",
            "cpu",
            "os",
            "architecture",
            "visible_cpus",
            "memory.max",
            "cpu.max",
        )
        current = environment()
        if previous["mode"] != args.mode or any(
            previous["environment"].get(k) != current.get(k) for k in keys
        ):
            parser.error("Режим/версии/оборудование изменились: новый output")
    else:
        write_json(
            meta_path,
            dict(
                mode=args.mode,
                started_utc=datetime.now(timezone.utc).isoformat(),
                environment=environment(),
                root_seed=ROOT_SEED,
                rng="PCG64",
                synthetic=True,
                seed_scheme="SeedSequence([2026, experiment, case,n,rep])",
                sizes=SIZES if args.mode == "full" else SIZES[:3],
                convergence_repeats=30 if args.mode == "full" else 3,
                interval_repeats=1000 if args.mode == "full" else 50,
                timing_repeats=10 if args.mode == "full" else 2,
                assumptions=[
                    "iid",
                    "independent_scenarios",
                    "finite_variance",
                    "float64",
                ],
            ),
        )
    if args.memory_only:
        if not args.resume or not (output / "5" / "done.json").exists():
            parser.error("--memory-only требует завершённую серию5 и --resume")
        memory = []
        for n in SIZES if args.mode == "full" else SIZES[:3]:
            for case_id, operation in enumerate(OPERATIONS):
                seed = seed_for(5, case_id, n, 100)
                response = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "benchmarks.experiments",
                        "--memory-worker",
                        operation,
                        "--n",
                        str(n),
                        "--seed",
                        str(seed),
                    ],
                    text=True,
                    encoding="utf-8",
                    capture_output=True,
                    check=True,
                )
                memory.append(json.loads(response.stdout))
        write_csv(output / "5" / "memory.csv", memory)
        with (output / "5" / "summary.csv").open(
            encoding="utf-8", newline=""
        ) as file:
            summary = [
                {
                    k: v if k == "operation" else float(v)
                    for k, v in row.items()
                }
                for row in csv.DictReader(file)
            ]
        performance_figures(output / "5", summary, memory)
        print("Отдельные измерения памяти завершены", flush=True)
        return
    functions = {
        "practical": lambda p, f: practical(p),
        "1": mathematical,
        "2": convergence,
        "3": intervals,
        "4": tails,
        "5": performance,
    }
    for key in args.experiments.split(","):
        if key not in functions:
            parser.error(f"Неизвестная серия: {key}")
        target = output / key
        target.mkdir(exist_ok=True)
        if (target / "done.json").exists():
            print(f"{key}: уже завершено", flush=True)
            continue
        print(f"{key}: запуск", flush=True)
        try:
            functions[key](target, args.mode == "full")
        except Exception as exc:
            write_json(
                target / "failure.json",
                {
                    "error": repr(exc),
                    "utc": datetime.now(timezone.utc).isoformat(),
                },
            )
            raise
        write_json(
            target / "done.json",
            {"finished_utc": datetime.now(timezone.utc).isoformat()},
        )
        print(f"{key}: завершено", flush=True)
    print(f"Результаты: {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
