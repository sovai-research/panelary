"""The receipt: right sums, honest splits, and a link that says the same."""

from __future__ import annotations

import asyncio
import contextvars
import io
import subprocess
import sys
import threading
import warnings
from datetime import date
from urllib.parse import unquote, urlsplit

import numpy as np
import polars as pl
import pytest

import panelary as pn
from panelary._internal import _meter, _receipt
from panelary._internal._meter import billed, note_size


class Clock:
    """A processor clock that moves only when a test says so."""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def work(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    c = Clock()
    monkeypatch.setattr(_meter, "cpu_clock", c)
    monkeypatch.setattr(_meter, "wall_clock", c)
    return c


def _model(clock: Clock, name: str = "PyraImpute"):
    @billed(name)
    def run(seconds: float, rows: int = 30_000, columns: int = 4) -> str:
        note_size(rows, columns)
        clock.work(seconds)
        return "done"

    return run


def _read(link: str) -> dict[str, str]:
    """The parts of a link, read as the page reads them."""
    parts = urlsplit(link)
    assert (parts.scheme, parts.netloc, parts.path) == ("https", "nogpu.ai", "/receipt")
    assert not parts.query, "a query would be sent to the server"
    return {
        k: unquote(v) for k, v in (p.split("=", 1) for p in parts.fragment.split("&"))
    }


# ----- the sums ------------------------------------------------------------------


def test_arithmetic(clock: Clock) -> None:
    with pn.receipt(show=False) as r:
        clock.work(3600)
    assert r.cpu_seconds == r.wall_seconds == 3600
    assert r.cost == pytest.approx(0.085)
    assert r.gpu_seconds == pytest.approx(0.085 / 3.36 * 3600)
    with pn.receipt(cpu_rate=0.05, gpu_rate=2.0, show=False) as r:
        clock.work(720)
    assert r.cost == pytest.approx(0.01)
    assert r.gpu_seconds == pytest.approx(18)


@pytest.mark.parametrize("rate", [0, -1, float("nan"), float("inf")])
def test_a_rate_is_a_positive_price(rate: float) -> None:
    with pytest.raises(ValueError, match="cpu_rate"):
        pn.receipt(cpu_rate=rate)
    with pytest.raises(ValueError, match="gpu_rate"):
        pn.receipt(gpu_rate=rate)


def test_printed_text(clock: Clock, capsys: pytest.CaptureFixture[str]) -> None:
    impute, detect = _model(clock), _model(clock, "PyraDetect")
    with pn.receipt("Nightly  sensors") as r:
        impute(2.013)
        detect(0.310)
        clock.work(0.124)
    out = capsys.readouterr().out
    assert out == str(r) + "\n"
    assert out.splitlines()[:-1] == [
        "Receipt: Nightly sensors",
        "  PyraImpute  30,000 rows, 4 columns      2.0 s",
        "  PyraDetect  30,000 rows, 4 columns     310 ms",
        "  Everything else                        124 ms",
        "  CPU time                                2.4 s",
        "  Cost at $0.085 per core-hour        $0.000058",
        "An A100 at $3.36 an hour would have to finish in 62 ms to cost the same.",
    ]
    assert out.splitlines()[-1] == r.link


def test_other_prices_are_named_and_not_called_an_a100(clock: Clock) -> None:
    with pn.receipt(cpu_rate=0.05, gpu_rate=2, show=False) as r:
        clock.work(60)
    assert "Cost at $0.05 per core-hour" in str(r)
    assert "A GPU at $2.00 an hour would have to finish in 1.5 s" in str(r)
    assert "A100" not in str(r)


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (4.2e-7, "0.4 µs"),
        (6.2e-5, "62 µs"),
        (0.0042, "4.2 ms"),
        (0.0621, "62 ms"),
        (0.9997, "1.0 s"),
        (12.4, "12 s"),
        (59.7, "1 min 00 s"),
        (134, "2 min 14 s"),
        (3600, "1 h 00 min"),
        (4_000_000, "1,111 h 07 min"),
    ],
)
def test_durations(seconds: float, text: str) -> None:
    assert _receipt._duration(seconds) == text


@pytest.mark.parametrize(
    ("dollars", "text"),
    [
        (5.78e-5, "$0.000058"),
        (2.0e-7, "$0.00000020"),
        (0.0123, "$0.012"),
        (0.4567, "$0.46"),
        (0.996, "$1.00"),
        (1234.5, "$1,234.50"),
    ],
)
def test_money(dollars: float, text: str) -> None:
    assert _receipt._money(dollars) == text


def test_too_short_to_measure(clock: Clock) -> None:
    """Some clocks tick every 16 ms, so a quick block can read as nothing."""
    with pn.receipt(show=False) as r:
        pass
    assert r.cpu_seconds == r.cost == r.gpu_seconds == 0
    assert "Too short" in str(r)
    assert "would have to" not in str(r)
    assert _read(r.link)["c"] == "0"


# ----- who used what ---------------------------------------------------------------


def test_calls_of_one_model_share_a_line(clock: Clock) -> None:
    impute = _model(clock)
    with pn.receipt(show=False) as r:
        for _ in range(3):
            impute(1)
        impute(1, rows=10, columns=9)
    assert r.items == (("PyraImpute", 3, 90_000, 4, 3), ("PyraImpute", 1, 10, 9, 1))
    assert "90,000 rows, 4 columns, 3 calls" in str(r)


def test_a_call_inside_a_call_counts_once(clock: Clock) -> None:
    inner = _model(clock, "PyraDetect")

    @billed("PyraImpute")
    def outer() -> None:
        note_size(5, 2)
        clock.work(1)
        inner(2)

    with pn.receipt(show=False) as r:
        outer()
    assert r.items == (("PyraImpute", 3, 5, 2, 1),)
    assert r.cpu_seconds == 3


def test_a_receipt_inside_a_receipt(clock: Clock) -> None:
    impute = _model(clock)
    with pn.receipt(show=False) as day:
        impute(1)
        with pn.receipt(show=False) as hour:
            impute(2)
        impute(4)
    assert (hour.cpu_seconds, hour.items[0].cpu_seconds) == (2, 2)
    assert (day.cpu_seconds, day.items[0].cpu_seconds, day.items[0].calls) == (7, 7, 3)


def test_nothing_is_kept_without_a_receipt(clock: Clock) -> None:
    impute = _model(clock)
    assert impute(1) == "done"
    assert _meter._METER.get() is None and _meter._CALL.get() is None
    with pn.receipt(show=False) as r:
        pass
    impute(1)
    assert r.items == () and r.cpu_seconds == 0


def test_models_at_the_same_moment_never_add_up_to_more(clock: Clock) -> None:
    """The clock counts all threads, so two overlapping calls share it."""
    both, half = threading.Barrier(2), threading.Barrier(2)

    @billed("A")
    def first() -> None:
        both.wait()
        clock.work(4)
        half.wait()

    @billed("B")
    def second() -> None:
        both.wait()
        half.wait()

    with pn.receipt(show=False) as r:
        jobs = [
            threading.Thread(target=contextvars.copy_context().run, args=(job,))
            for job in (first, second)
        ]
        for job in jobs:
            job.start()
        for job in jobs:
            job.join()
        clock.work(1)
    assert {i.name: i.cpu_seconds for i in r.items} == {"A": 2, "B": 2}
    assert r.cpu_seconds == 5


def test_a_thread_that_outlives_the_receipt(clock: Clock) -> None:
    started, closed = threading.Event(), threading.Event()

    @billed("Late")
    def late() -> None:
        clock.work(1)
        started.set()
        closed.wait()
        clock.work(10)

    with pn.receipt(show=False) as r:
        job = threading.Thread(target=contextvars.copy_context().run, args=(late,))
        job.start()
        started.wait()
    closed.set()
    job.join()
    assert r.cpu_seconds == 1
    assert [i.cpu_seconds for i in r.items] == [1]


def test_tasks_keep_their_own_receipts(clock: Clock) -> None:
    async def job(name: str) -> _receipt.Receipt:
        with pn.receipt(show=False) as r:
            await asyncio.sleep(0)
            _model(clock, name)(1)
            await asyncio.sleep(0)
        return r

    async def main() -> list[_receipt.Receipt]:
        return list(await asyncio.gather(job("A"), job("B")))

    a, b = asyncio.run(main())
    assert [i.name for i in a.items] == ["A"]
    assert [i.name for i in b.items] == ["B"]


# ----- leaving the block -------------------------------------------------------------


def test_an_exception_passes_and_nothing_is_printed(
    clock: Clock, capsys: pytest.CaptureFixture[str]
) -> None:
    @billed("PyraImpute")
    def breaks() -> None:
        clock.work(1)
        raise KeyError("mine")

    with pytest.raises(KeyError, match="mine"), pn.receipt() as r:
        breaks()
    assert capsys.readouterr().out == ""
    assert (r.cpu_seconds, r.items[0].cpu_seconds) == (1, 1)
    assert _meter._METER.get() is None and _meter._CALL.get() is None


def test_show_false_prints_nothing(
    clock: Clock, capsys: pytest.CaptureFixture[str]
) -> None:
    with pn.receipt(show=False):
        clock.work(1)
    assert capsys.readouterr() == ("", "")


def test_one_receipt_can_be_used_again_but_not_twice_at_once(clock: Clock) -> None:
    r = pn.receipt(show=False)
    with r:
        clock.work(5)
        with pytest.raises(RuntimeError, match="already open"), r:
            pass
    with r:
        clock.work(2)
    assert r.cpu_seconds == 2


def test_a_console_without_greek_letters(
    clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="ascii"))
    with pn.receipt():
        clock.work(5e-5)
    sys.stdout.flush()
    assert b"50 us" in raw.getvalue()


# ----- the link ----------------------------------------------------------------------


def test_link_is_exactly_what_the_page_reads(clock: Clock) -> None:
    impute, detect = _model(clock), _model(clock, "PyraDetect")
    r = pn.receipt("Tür & Tor: 100%; #1", show=False)
    with r:
        impute(2.0131)
        detect(0.31)
        clock.work(0.5)
    assert r.link.split("#")[1].split("&n=")[0] == (
        f"v=1&c=2.823&w=2.823&d={date.today().isoformat()}&p={pn.__version__}"
    )
    assert r.link.endswith("&i=PyraImpute:2.013:30000:4;PyraDetect:0.31:30000:4")
    assert _read(r.link)["n"] == "Tür & Tor: 100%; #1"
    assert r.link.isascii()


@pytest.mark.parametrize("seconds", [1.23456e-7, 0.00098765, 7.5, 123456.7])
def test_link_numbers_have_no_exponent(clock: Clock, seconds: float) -> None:
    with pn.receipt(show=False) as r:
        clock.now = 0.0
        r._meter._last = 0.0
        clock.work(seconds)
    c = _read(r.link)["c"]
    assert "e" not in c.lower()
    assert float(c) == pytest.approx(seconds, rel=5e-4)


def test_link_keeps_the_longest_name_and_the_dearest_items(clock: Clock) -> None:
    with pn.receipt("ü" * 80, show=False) as r:
        for k in range(15):
            _model(clock, f"M{k}")(1 + k)
    parts = _read(r.link)
    assert parts["n"] == "ü" * 60
    assert [i.split(":")[0] for i in parts["i"].split(";")] == [
        f"M{k}" for k in range(3, 15)
    ]
    assert len(r.items) == 15
    assert "Everything else" in str(r)


def test_link_leaves_out_what_there_is_not(clock: Clock) -> None:
    with pn.receipt(show=False) as r:
        clock.work(1)
    assert set(_read(r.link)) == {"v", "c", "w", "d", "p"}


# ----- the real models ---------------------------------------------------------------


def _panel() -> pl.DataFrame:
    rng = np.random.default_rng(0)
    common = rng.normal(size=300)
    return pl.DataFrame(
        {
            "sensor": ["A"] * 300 + ["B"] * 300,
            "hour": list(range(300)) * 2,
            "inside": np.tile(20 + common, 2),
            "outside": np.tile(10 + 2 * common, 2) + 0.1 * rng.normal(size=600),
        }
    )


def test_the_models_are_itemised() -> None:
    df = _panel()
    gappy = df.with_columns(inside=pl.when(pl.col("hour") != 250).then("inside"))
    with pn.receipt(show=False) as r:
        pn.pyra.impute(gappy)
        pn.impute(gappy, method="pyra", entity="sensor", time="hour")
        pn.pyra.detect(df, columns="inside", normal=200)
        pn.pyra.monitor(df)
        pn.pyra.change(df)
        pn.pyra.select(df, target="outside", k=1)
    found = [(i.name, i.rows, i.columns, i.calls) for i in r.items]
    assert found == [
        ("PyraImpute", 1200, 2, 2),
        ("PyraDetect", 600, 1, 1),
        ("PyraMonitor", 600, 2, 1),
        ("PyraChange", 600, 2, 1),
        ("PyraSelect", 600, 2, 1),
    ]
    assert sum(i.cpu_seconds for i in r.items) <= r.cpu_seconds + 1e-9


def test_the_models_that_need_scipy_are_itemised() -> None:
    pytest.importorskip("scipy")
    df = _panel()
    with pn.receipt(show=False) as r:
        pn.pyra.forecast(df, column="inside", horizon=3)
        pn.pyra.cluster(df, n_clusters=2)
        pn.pyra.map(df.with_columns(sensor=pl.int_range(600) // 20))
    assert [i.name for i in r.items] == ["PyraForecast", "PyraCluster", "PyraMap"]


def test_boost_is_itemised_once_for_fit_and_once_for_predict() -> None:
    pytest.importorskip("catboost")
    pytest.importorskip("scipy")
    x = np.random.default_rng(0).normal(size=(200, 3))
    with pn.receipt(show=False) as r:
        model = pn.pyra.PyraBoost().fit(x, x[:, 0] > 0)
        model.predict(x[:50])
    assert [(i.name, i.rows, i.columns, i.calls) for i in r.items] == [
        ("PyraBoost.fit", 200, 3, 1),
        ("PyraBoost.predict", 50, 3, 1),
    ]


def test_every_panel_function_is_itemised() -> None:
    pytest.importorskip("scipy")
    names = [n for n in pn.pyra.__all__ if n.islower()]
    assert [n for n in names if not hasattr(getattr(pn.pyra, n), "__wrapped__")] == []


def test_warnings_still_point_at_the_caller() -> None:
    df = _panel()
    broken = df.with_columns(inside=pl.when(pl.col("hour") > 290).then("inside"))
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        pn.pyra.impute(broken)
    assert [w.filename for w in seen] == [__file__]


def test_real_work_takes_real_time() -> None:
    with pn.receipt(show=False) as r:
        end = _meter.cpu_clock() + 0.2
        while _meter.cpu_clock() < end:
            pass
    assert 0.15 < r.cpu_seconds < 5
    assert r.wall_seconds > 0.1


def test_import_loads_no_receipt() -> None:
    code = (
        "import sys, panelary as pn; "
        "assert 'panelary._internal._receipt' not in sys.modules; "
        "assert 'panelary._internal._meter' not in sys.modules; "
        "import panelary.pyra._impute; "
        "assert 'panelary._internal._receipt' not in sys.modules; "
        "pn.receipt; assert 'receipt' in dir(pn) and 'receipt' in pn.__all__"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
