"""What a piece of work cost on this processor, printed as a receipt."""

from __future__ import annotations

import math
from datetime import date
from decimal import Decimal
from types import TracebackType
from typing import NamedTuple
from urllib.parse import quote

from panelary._internal._meter import Meter

#: Dollars per hour, from the default rate card of https://nogpu.ai.
CPU_RATE = 0.085
GPU_RATE = 3.36

_PAGE = "https://nogpu.ai/receipt"
_MOST_ITEMS = 12
_LONGEST_NAME = 60


class Item(NamedTuple):
    """All calls of one model on tables of the same width."""

    name: str
    cpu_seconds: float
    rows: int
    columns: int
    calls: int


class Receipt:
    """The result of :func:`panelary.receipt`. Its docstring lists the values."""

    def __init__(
        self,
        name: str | None = None,
        *,
        cpu_rate: float = CPU_RATE,
        gpu_rate: float = GPU_RATE,
        show: bool = True,
    ) -> None:
        for label, rate in (("cpu_rate", cpu_rate), ("gpu_rate", gpu_rate)):
            if not (math.isfinite(rate) and rate > 0):
                raise ValueError(f"`{label}` must be a positive price, got {rate}")
        self.name = " ".join(str(name).split()) if name else None
        self.cpu_rate = float(cpu_rate)
        self.gpu_rate = float(gpu_rate)
        self.show = show
        self.cpu_seconds = 0.0
        self.wall_seconds = 0.0
        self.items: tuple[Item, ...] = ()
        self._day = date.today()
        self._meter: Meter | None = None

    def __enter__(self) -> Receipt:
        if self._meter is not None:
            raise RuntimeError("This receipt is already open")
        self._day = date.today()
        self._meter = Meter()
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        meter, self._meter = self._meter, None
        assert meter is not None
        meter.close()
        self.cpu_seconds, self.wall_seconds = meter.cpu_seconds, meter.wall_seconds
        found: dict[tuple[str, int], Item] = {}
        for line in meter.lines:
            rows, columns = line.rows or 0, line.columns or 0
            key = (line.name, columns)
            old = found.get(key, Item(line.name, 0.0, 0, columns, 0))
            found[key] = Item(
                line.name,
                old.cpu_seconds + line.cpu_seconds,
                old.rows + rows,
                columns,
                old.calls + 1,
            )
        self.items = tuple(found.values())
        if kind is None and self.show:
            _print(str(self))

    @property
    def cost(self) -> float:
        """Dollars for the processor time."""
        return self.cpu_seconds / 3600 * self.cpu_rate

    @property
    def gpu_seconds(self) -> float:
        """How long the GPU can be rented for the same money."""
        return self.cost / self.gpu_rate * 3600

    @property
    def link(self) -> str:
        """The same receipt as a page. Everything after ``#`` stays in the browser."""
        from panelary import __version__

        parts = [
            "v=1",
            f"c={_digits(self.cpu_seconds)}",
            f"w={_digits(self.wall_seconds)}",
            f"d={self._day.isoformat()}",
            f"p={quote(__version__, safe='')}",
        ]
        if self.name:
            parts.append(f"n={quote(self.name[:_LONGEST_NAME], safe='')}")
        items = [
            f"{quote(i.name, safe='')}:{_digits(i.cpu_seconds)}:{i.rows}:{i.columns}"
            for i in self._shown()
        ]
        if items:
            parts.append(f"i={';'.join(items)}")
        return f"{_PAGE}#{'&'.join(parts)}"

    def _shown(self) -> list[Item]:
        """The items that fit: the most expensive ones, in the order they ran."""
        keep = sorted(self.items, key=lambda i: -i.cpu_seconds)[:_MOST_ITEMS]
        return [i for i in self.items if i in keep]

    def __str__(self) -> str:
        shown = self._shown()
        lines = [
            (i.name, _size(i), _duration(i.cpu_seconds) if i.cpu_seconds else "0 ms")
            for i in shown
        ]
        if shown:
            rest = max(self.cpu_seconds - sum(i.cpu_seconds for i in shown), 0.0)
            lines.append(("Everything else", "", _duration(rest)))
        out = [f"Receipt: {self.name}" if self.name else "Receipt"]
        if self.cpu_seconds > 0:
            lines.append(("CPU time", "", _duration(self.cpu_seconds)))
            rate = f"Cost at {_price(self.cpu_rate)} per core-hour"
            lines.append((rate, "", _money(self.cost)))
            gpu = "An A100" if self.gpu_rate == GPU_RATE else "A GPU"
            end = [
                f"{gpu} at {_price(self.gpu_rate)} an hour would have to finish in "
                f"{_duration(self.gpu_seconds)} to cost the same.",
                self.link,
            ]
        else:
            end = ["Too short for the clock of this computer to measure."]
        first = max((len(n) for n, size, _ in lines if size), default=0)
        left = [f"{n:<{first}}  {size}" if size else n for n, size, _ in lines]
        width = max((len(x) for x in left), default=0)
        last = max((len(x) for _, _, x in lines), default=0)
        out += [
            f"  {x:<{width}}  {value:>{last}}"
            for x, (_, _, value) in zip(left, lines, strict=True)
        ]
        return "\n".join(out + end)

    def __repr__(self) -> str:
        return (
            f"Receipt(cpu_seconds={self.cpu_seconds:.4g}, cost={self.cost:.2g}, "
            f"items={len(self.items)})"
        )


def receipt(
    name: str | None = None,
    *,
    cpu_rate: float = CPU_RATE,
    gpu_rate: float = GPU_RATE,
    show: bool = True,
) -> Receipt:
    """Print what a block of code cost on this CPU, and what a GPU would have to beat.

    Use it as ``with pn.receipt():``. It adds up the processor time of the block,
    turns it into money, and says how quickly a rented GPU would have to finish
    to cost the same. Any code can go inside. The ``pn.pyra`` models get a line
    each.

    Parameters
    ----------
    name : str, optional
        A title for the receipt.
    cpu_rate : float, default 0.085
        Dollars per CPU core-hour.
    gpu_rate : float, default 3.36
        Dollars per GPU-hour. Both defaults are the default rate card of
        https://nogpu.ai, where the GPU is an NVIDIA A100.
    show : bool, default True
        Print the receipt at the end. With ``False``, only keep the values.

    Returns
    -------
    Receipt
        A context manager. After the block it holds ``cpu_seconds`` and
        ``wall_seconds``; ``cost`` in dollars; ``gpu_seconds``, how long the GPU
        can be rented for that money; ``items``, one entry per model with its
        ``name``, ``cpu_seconds``, ``rows``, ``columns`` and ``calls``; and
        ``link``. ``str()`` gives the printed text.

    Raises
    ------
    ValueError
        If a rate is not a positive number.

    Notes
    -----
    **It is arithmetic on prices.** It does not run anything on a GPU and does
    not say that a GPU would be slower. A core of a laptop is not a core in the
    cloud either, so the cost is that of renting a core for the same time.

    **Nothing is sent.** The link opens the same receipt on nogpu.ai. The numbers
    stand after the ``#``, a part that a browser keeps to itself.

    The time is that of all threads of this process together. Other work that
    this process does meanwhile counts too, and work in other processes or on a
    GPU does not. Models that run at the same moment share that time equally.
    If the block raises, nothing is printed.

    Examples
    --------
    >>> import panelary as pn
    >>> with pn.receipt("a million squares", show=False) as r:
    ...     total = sum(i * i for i in range(1_000_000))
    >>> r.cost == r.cpu_seconds / 3600 * 0.085
    True
    >>> r.link.split("#")[0]
    'https://nogpu.ai/receipt'
    """
    return Receipt(name, cpu_rate=cpu_rate, gpu_rate=gpu_rate, show=show)


def _digits(x: float) -> str:
    """Four significant digits, never with an exponent."""
    return format(Decimal(f"{x:.4g}"), "f")


def _size(item: Item) -> str:
    rows = f"{item.rows:,} row{'' if item.rows == 1 else 's'}"
    columns = f"{item.columns:,} column{'' if item.columns == 1 else 's'}"
    times = f", {item.calls:,} calls" if item.calls > 1 else ""
    return f"{rows}, {columns}{times}"


def _duration(seconds: float) -> str:
    for scale, unit in ((1e-6, "µs"), (1e-3, "ms"), (1.0, "s")):
        value = seconds / scale
        if round(value) < (1000 if unit != "s" else 60):
            return f"{value:.1f} {unit}" if value < 9.95 else f"{value:.0f} {unit}"
    whole = round(seconds)
    if whole < 3600:
        return f"{whole // 60} min {whole % 60:02d} s"
    minutes = round(seconds / 60)
    return f"{minutes // 60:,} h {minutes % 60:02d} min"


def _money(dollars: float) -> str:
    """Two digits that matter below a dollar, cents above it."""
    if dollars >= 0.995:
        return f"${dollars:,.2f}"
    return f"${format(Decimal(f'{dollars:.1e}'), 'f')}"


def _price(rate: float) -> str:
    whole, _, part = format(Decimal(f"{rate:.6g}"), "f").partition(".")
    return f"${whole}.{part:0<2}"


def _print(text: str) -> None:
    try:
        print(text)
    except UnicodeEncodeError:  # a console without the Greek letter
        print(text.replace("µs", "us"))
