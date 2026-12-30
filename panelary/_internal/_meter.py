"""Who used the processor: the bookkeeping behind :func:`panelary.receipt`.

A model carries the mark :func:`billed`. While no receipt is open, the mark
reads one context variable and does nothing else.
"""

from __future__ import annotations

import functools
import threading
import time
from collections.abc import Callable
from contextvars import ContextVar, Token
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
T = TypeVar("T")

cpu_clock = time.process_time
wall_clock = time.perf_counter


class Line:
    """One call of one model."""

    __slots__ = ("columns", "cpu_seconds", "name", "rows")

    def __init__(self, name: str) -> None:
        self.name = name
        self.cpu_seconds = 0.0
        self.rows: int | None = None
        self.columns: int | None = None


class Meter:
    """Splits the processor time of this process over the models at work.

    The clock counts all threads together, so it cannot say which thread used
    what. Whenever a model starts or stops, the time since the last such moment
    goes to the models that were running, in equal parts. The lines therefore
    never add up to more than the total.
    """

    def __init__(self) -> None:
        self.parent = _METER.get()
        self.lines: list[Line] = []
        self.cpu_seconds = 0.0
        self.wall_seconds = 0.0
        self._running: list[Line] = []
        self._lock = threading.Lock()
        self._open = True
        self._token: Token[Meter | None] = _METER.set(self)
        self._began = wall_clock()
        self._last = cpu_clock()

    def _settle(self) -> None:
        now = cpu_clock()
        spent, self._last = now - self._last, now
        self.cpu_seconds += spent
        for line in self._running:
            line.cpu_seconds += spent / len(self._running)

    def start(self, line: Line) -> None:
        with self._lock:
            if self._open:
                self._settle()
                self.lines.append(line)
                self._running.append(line)

    def stop(self, line: Line) -> None:
        with self._lock:
            if self._open and line in self._running:
                self._settle()
                self._running.remove(line)

    def close(self) -> None:
        with self._lock:
            self._settle()
            self.wall_seconds = wall_clock() - self._began
            self._open = False
        _METER.reset(self._token)


#: The innermost open receipt here, and the lines of the call that is running.
_METER: ContextVar[Meter | None] = ContextVar("panelary_receipt", default=None)
_CALL: ContextVar[tuple[Line, ...] | None] = ContextVar("panelary_call", default=None)


def billed(name: str) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """Give each call its own line on every open receipt.

    A marked call inside a marked call belongs to the outer one.
    """

    def mark(function: Callable[P, T]) -> Callable[P, T]:
        @functools.wraps(function)
        def run(*args: P.args, **kwargs: P.kwargs) -> T:
            meter = _METER.get()
            if meter is None or _CALL.get() is not None:
                return function(*args, **kwargs)
            open_lines = []
            while meter is not None:
                open_lines.append((meter, Line(name)))
                meter = meter.parent
            token = _CALL.set(tuple(line for _, line in open_lines))
            for each, line in open_lines:
                each.start(line)
            try:
                return function(*args, **kwargs)
            finally:
                for each, line in open_lines:
                    each.stop(line)
                _CALL.reset(token)

        return run

    return mark


def note_size(rows: int, columns: int) -> None:
    """Say how much the running call reads. The first word counts."""
    for line in _CALL.get() or ():
        if line.rows is None:
            line.rows, line.columns = int(rows), int(columns)
