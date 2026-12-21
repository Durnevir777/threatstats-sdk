"""Состояние с ревизиями: устаревшие результаты задач не принимаются."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Ticket:
    """Идентификатор операции и ревизия параметров на момент запуска."""

    identifier: int
    revision: int
    kind: str


class Session:
    """Состояние приложения, изменяемое только главным потоком Tk."""

    def __init__(self) -> None:
        self.revision = 0
        self.counter = 0
        self.ticket: Ticket | None = None
        self.data: Any = None
        self.analysis: Any = None
        self.closed = False

    @property
    def busy(self) -> bool:
        return self.ticket is not None

    def invalidate(self, *, drop_data: bool) -> None:
        """Отозвать оценки после правок; данные можно оставить для пересчёта
        уровня/порога.
        """
        self.revision += 1
        self.analysis = None
        if drop_data:
            self.data = None

    def begin(self, kind: str) -> Ticket:
        """Зарегистрировать единственную операцию."""
        if self.closed or self.busy:
            raise RuntimeError(
                "Приложение закрывается или уже выполняет операцию"
            )
        self.counter += 1
        self.ticket = Ticket(self.counter, self.revision, kind)
        return self.ticket

    def finish(self, ticket: Ticket, value: Any) -> bool:
        """Принять результат только от текущей ревизии и ожидаемой операции."""
        if self.closed or ticket != self.ticket:
            return False
        self.ticket = None
        if ticket.revision != self.revision:
            return False
        if ticket.kind in ("simulate", "analyze", "import"):
            self.analysis = value
            self.data = value.data
        return True

    def cancel(self) -> None:
        """Отозвать выполняемую задачу и её будущий результат."""
        self.ticket = None
        self.revision += 1

    def close(self) -> None:
        """Запретить новые операции и освободить ссылки на данные."""
        self.closed = True
        self.cancel()
        self.data = self.analysis = None
