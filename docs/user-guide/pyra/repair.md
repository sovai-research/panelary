# Repair a broken line, seven ways

A sensor drops out, sticks, jumps, or is knocked out of place. Each kind of damage has a
short repair made of the functions you already have in `pn.pyra`. This page shows seven,
from the easiest to the hardest.

They share one idea. Sensors that sit together move together, so the healthy ones know
roughly what the broken one should say.

## Try it here

<iframe src="https://nogpu.ai/embed/all" title="One line broken in seven ways, and each repaired by Panelary" loading="lazy" width="100%" height="980" style="border: 0"></iframe>

One line, broken in seven ways, and each repaired by the recipes below. Press one to break it
yourself. It then runs in your browser, and nothing you do there is sent anywhere.
[Open it on its own page](https://nogpu.ai/embed/all).

## Which repair do I need?

| What went wrong | Repair | Uses | Can it see the future? |
| --- | --- | --- | --- |
| [A piece is missing](#a-piece-is-missing) | Fill it | `impute` | No |
| [The tops are cut off](#the-tops-are-cut-off) | Blank them, fill them | `impute` | No, once you know the ceiling |
| [One reading is wrong](#one-reading-is-wrong) | Find it, ask the others | `detect`, `impute` | **Yes** |
| [It is stuck](#it-is-stuck) | The same | `detect`, `impute` | **Yes** |
| [It shakes](#it-shakes) | The same, with a live alarm | `monitor`, `detect`, `impute` | The alarm no, the repair **yes** |
| [The rest has moved](#the-rest-has-moved) | Find the hour, move it back | `impute`, `change` | **Yes** |
| [The end is missing](#the-end-is-missing) | Forecast it | `forecast` | No |

A repair that sees the future is fine for cleaning up the past. Do not use its result as an
input to a forecast or a backtest.

## A table to break

Four sensors in one greenhouse, one row an hour, for 30 days. We made the readings up. The
first 480 hours are healthy: that is where the models learn what is normal.

```python
import numpy as np
import polars as pl
import panelary as pn

rng = np.random.default_rng(0)
hour = np.arange(720)
sun = np.sin(2 * np.pi * (hour - 8) / 24)
weather = np.zeros(720)
for t in hour[1:]:
    weather[t] = 0.97 * weather[t - 1] + rng.normal(scale=0.4)
noise = rng.normal(scale=0.2, size=(4, 720))
good = pl.DataFrame({
    "house": "greenhouse",
    "hour": hour,
    "inside": 20 + 2.0 * sun + 0.9 * weather + noise[0],
    "outside": 12 + 4.0 * sun + 1.5 * weather + noise[1],
    "humidity": 70 - 5.0 * sun - 2.0 * weather + noise[2],
    "soil": 30 + 1.5 * sun + 0.5 * weather + noise[3],
})
piece = pl.col("hour").is_between(560, 599)  # the 40 hours we will damage


def miss(fixed, hours=piece):
    """How many degrees a line is off, on average, in these hours."""
    return good.select((fixed - pl.col("inside")).abs().filter(hours).mean()).item()
```

## A piece is missing

[`impute`](impute.md) reads the other columns in the same row, and how `inside` has lately
differed from them. `warmup` is the number of healthy rows it learns from.

```python
df = good.with_columns(inside=pl.when(~piece).then("inside"))

fixed = pn.pyra.impute(df, warmup=480)["inside"]
print(f"{miss(fixed):.2f} degrees off")
```

```text
0.15 degrees off
```

## The tops are cut off

A sensor at the end of its range writes the same highest value again and again. Those
readings are not missing, but they are not true either. Blank them, fill them, and use the
one thing they do tell you: the real value was at least that high.

```python
topped = pl.when(pl.col("hour") >= 480).then(pl.col("inside").clip(upper_bound=21))
df = good.with_columns(inside=topped.otherwise("inside"))

ceiling = df["inside"][480:].max()
cut = (pl.col("inside") >= ceiling) & (pl.col("hour") >= 480)
blank = df.with_columns(inside=pl.when(~cut).then("inside"))
filled = pn.pyra.impute(blank, warmup=480)["inside"]
fixed = filled.clip(ceiling).zip_with(blank["inside"].is_null(), filled)

tops = blank["inside"].is_null()
print(f"{miss(df['inside'], tops):.2f} degrees off before, {miss(fixed, tops):.2f} after")
```

```text
0.83 degrees off before, 0.19 after
```

## One reading is wrong

Nobody marks a wrong reading for you. So [`detect`](detect.md) scores every hour, and every
hour that looks odder than all the healthy ones becomes a suspect. Suspects include good
readings close to the bad one. So `impute` works out what the other sensors say each suspect
should be, and only readings that disagree are replaced.

```python
from itertools import pairwise


def repair(df, agree=1.25, between=12):
    inside = df["inside"]
    # Which hours look odder than any healthy one?
    scores = pn.pyra.detect(df, columns="inside", normal=480)["anomaly_score"]
    odd = scores > scores[:480].max()
    # What do the three other sensors say about them?
    blank = df.with_columns(inside=pl.when(~odd).then("inside"))
    filled = pn.pyra.impute(blank, warmup=480)["inside"]
    # Keep a reading they agree with. What lies between two wrong ones is wrong too.
    wrong = (odd & ((filled - inside).abs() > agree)).to_numpy(writable=True)
    for a, b in pairwise(wrong.nonzero()[0]):
        wrong[a:b] |= b - a <= between
    return filled.zip_with(pl.Series(wrong), inside)


one = pl.col("hour") == 575
df = good.with_columns(inside=pl.when(one).then(26.0).otherwise("inside"))
fixed = repair(df)
print(f"{miss(df['inside'], one):.2f} degrees off before, {miss(fixed, one):.2f} after")
print((fixed != df["inside"]).sum(), "reading changed")
```

```text
6.03 degrees off before, 0.45 after
1 reading changed
```

Two numbers here are yours to choose. `agree` is how far a reading may be from what the
others say, in the units of the column. Set it to the smallest error that would bother you.
`between` is how many hours may lie between two wrong readings before the ones in the middle
are trusted again.

## It is stuck

A frozen sensor repeats its last reading. Every single value looks fine, and only the
pattern is wrong. The same repair finds it.

```python
last = good["inside"][559]
df = good.with_columns(inside=pl.when(piece).then(last).otherwise("inside"))

fixed = repair(df)
print(f"{miss(df['inside']):.2f} degrees off before, {miss(fixed):.2f} after")
```

```text
1.51 degrees off before, 0.21 after
```

## It shakes

The repair is the same again. But you would rather know at once, and for that there is
[`monitor`](monitor.md). It reads one row at a time and never looks ahead.

```python
shaking = pl.Series(np.random.default_rng(1).normal(scale=2.5, size=720))
shaken = pl.when(piece).then(pl.col("inside") + shaking)
df = good.with_columns(inside=shaken.otherwise("inside"))

watched = pn.pyra.monitor(df, columns="inside", history=480)
print("alarm at hour", watched.filter("alarm")["hour"][0])

fixed = repair(df)
print(f"{miss(df['inside']):.2f} degrees off before, {miss(fixed):.2f} after")
```

```text
alarm at hour 571
2.32 degrees off before, 0.15 after
```

The shaking began at hour 560, so the alarm came eleven hours later.

## The rest has moved

From one hour on, everything is too high and arrives late: somebody moved the sensor, or its
clock. Nothing is missing, so filling alone would throw good readings away. Find the hour it
began with [`change`](change.md), work out how far and how late, and move the line back.

`change` reads the gap between the sensor and what the others say it should be. It gets the
size of the gap as a second column, because it needs two to notice a shift in level.

```python
from panelary.pyra import PyraChange

late = np.r_[good["inside"][:600], good["inside"][596:716] + 3.5]  # 3.5 up and 4 hours late
df = good.with_columns(inside=pl.Series(late))

inside = df["inside"].to_numpy()
hidden = df.with_columns(inside=pl.when(pl.col("hour") < 480).then("inside"))
expected = pn.pyra.impute(hidden, warmup=480)["inside"].to_numpy()
# From which hour is it away from that?
gap = (inside - expected)[480:]
found = PyraChange().fit(np.column_stack((gap, abs(gap))))
start = 480 + found.changes_[found.strength_.argmax()]


# How many hours late, and how far up, fits best?
def apart(late):
    gap = inside[start + late :] - expected[start : len(inside) - late]
    return abs(gap - np.median(gap)).mean(), late, np.median(gap)


_, late, up = min(apart(late) for late in range(13))
back = np.r_[inside[:start], inside[start + late :] - up, [None] * late]
moved = df.with_columns(inside=pl.Series(back.astype(float), nan_to_null=True))
fixed = pn.pyra.impute(moved, warmup=480)["inside"]

rest = pl.col("hour") >= 600
print(f"from hour {start}: {up:.1f} up, {late} hours late")
print(f"{miss(df['inside'], rest):.2f} degrees off before, {miss(fixed, rest):.2f} after")
```

```text
from hour 600: 3.6 up, 4 hours late
3.47 degrees off before, 0.05 after
```

If `change` finds nothing, `strength_` is empty and `argmax` fails. Check `found.changes_`
first when you do not already know that something moved.

## The end is missing

This is the hard one. When all four sensors stop, no neighbour is left to ask, and
[`forecast`](forecast.md) has only the past.

```python
df = good[:648]

ahead = pn.pyra.forecast(df, column="inside", horizon=72, season=24)
fixed = df["inside"].append(ahead["mean"])

end = pl.col("hour") >= 648
print(f"{miss(fixed, end):.2f} degrees off")
```

```text
0.99 degrees off
```

A series on its own gets a warning, because its range would be too narrow. The mean is still
usable. Compare it with the simplest thing you could do: on the chart above, repeating the
last day does just as well on average.

## When not to use this

- **The sensors have nothing to do with each other.** Then there is nobody to ask. `impute`
  falls back on the daily pattern, and the other repairs lose their check.
- **All of them broke together.** The repair trusts the other columns. If the damage is in
  those too, it can turn a good reading into a bad one.
- **There is no healthy stretch to learn from.** Every recipe here needs one.
- **The odd reading may be the news.** A repair removes what the other sensors did not see.
  That includes a real fire next to one of them. Keep the raw column, and look at what was
  changed.
- **You need the answer live.** `detect` and `change` read the whole recording. Use
  `monitor` for the alarm, and `impute` for the hours after it.
