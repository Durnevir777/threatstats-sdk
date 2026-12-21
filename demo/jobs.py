"""Один изолированный процесс на операцию, без обращений к Tkinter."""

from dataclasses import dataclass
import multiprocessing as mp
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import threatstats as sdk

from .logic import (
    Analysis,
    analyze,
    build_figure,
    run_simulation,
    save_analysis,
    user_error,
)


@dataclass(frozen=True)
class Request:
    """Сериализуемая команда со снимком аргументов."""

    kind: str
    arguments: tuple[Any, ...]


def execute(request: Request) -> Any:
    """Выполнить CPU/I/O вне главного потока интерфейса."""
    if request.kind == "simulate":
        return run_simulation(*request.arguments)
    if request.kind == "analyze":
        return analyze(*request.arguments)
    if request.kind == "import":
        path, currency, period, column, delimiter, confidence, threshold = (
            request.arguments
        )
        data = sdk.load_csv(
            Path(path),
            currency=currency,
            period=period,
            column=column,
            delimiter=delimiter,
        )
        if data.losses.size > 1_000_000:
            raise ValueError(
                "В демонстрации разрешён импорт до 1 000 000 строк"
            )
        return analyze(data, confidence, threshold)
    if request.kind == "plot":
        return build_figure(*request.arguments)
    if request.kind == "export":
        return save_analysis(*request.arguments)
    raise ValueError("Неизвестная операция приложения")


def _worker(connection: Connection, request: Request) -> None:
    try:
        try:
            response = (True, execute(request))
        except Exception as exc:
            response = (False, user_error(exc))
        connection.send(response)
    except (BrokenPipeError, EOFError, OSError):
        pass  # Окно закрыто, результат больше не нужен.
    finally:
        connection.close()


class JobRunner:
    """Запуск/опрос без Tk-callback из worker; закрытие прекращает процесс."""

    def __init__(self) -> None:
        self.context = mp.get_context("spawn")
        self.process: mp.Process | None = None
        self.connection: Connection | None = None

    def start(self, request: Request) -> None:
        """Запустить одну задачу; повторный запуск до завершения запрещён."""
        if self.process is not None:
            raise RuntimeError("Вычисление уже выполняется")
        receiver, sender = self.context.Pipe(duplex=False)
        process = self.context.Process(
            target=_worker, args=(sender, request), daemon=True
        )
        try:
            process.start()
        except BaseException:
            receiver.close()
            sender.close()
            raise
        sender.close()
        self.process, self.connection = process, receiver

    def poll(self) -> tuple[bool, Any] | None:
        """Получить результат, ошибку или None; вызывается только главным
        потоком.
        """
        if self.process is None:
            return None
        if self.connection.poll():
            try:
                result = self.connection.recv()
                if result[0] and isinstance(result[1], Analysis):
                    result[1].data.losses.flags.writeable = False
            except (EOFError, OSError) as exc:
                result = (
                    False,
                    f"Рабочий процесс завершился без результата: {exc}",
                )
            self.close()
            return result
        if self.process.exitcode is not None:
            code = self.process.exitcode
            self.close()
            return False, f"Рабочий процесс неожиданно завершился (код {code})"
        return None

    def close(self) -> None:
        """Прекратить задачу, закрыть канал и ограниченно дождаться
        освобождения ресурсов.
        """
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        if self.process is not None:
            self.process.join(timeout=0.05)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=1)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=1)
            self.process.close()
            self.process = None
