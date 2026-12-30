# What did that cost?

`pn.receipt` prints a receipt for a piece of work. It says how much processor time the
work took, what that time costs to rent, and how quickly a rented GPU would have to
finish to cost the same.

```python
import numpy as np
import polars as pl
import panelary as pn

rng = np.random.default_rng(0)
hour = np.tile(np.arange(500), 60)
day = np.sin(2 * np.pi * hour / 24)
df = pl.DataFrame({
    "sensor": np.repeat(np.arange(60), 500),
    "hour": hour,
    "inside": 20 + day + rng.normal(scale=0.1, size=30_000),
    "outside": 12 + 4 * day + rng.normal(scale=0.1, size=30_000),
})
gappy = df.with_columns(inside=pl.when(pl.col("hour") % 60 > 5).then("inside"))

with pn.receipt("Nightly sensors") as r:
    filled = pn.pyra.impute(gappy)
    scores = pn.pyra.detect(df, normal=200)
```

```text
Receipt: Nightly sensors
  PyraImpute  30,000 rows, 2 columns      203 ms
  PyraDetect  30,000 rows, 2 columns      205 ms
  Everything else                          67 µs
  CPU time                                409 ms
  Cost at $0.085 per core-hour        $0.0000097
An A100 at $3.36 an hour would have to finish in 10 ms to cost the same.
https://nogpu.ai/receipt#v=1&c=0.4089&w=0.3798&d=2026-12-30&p=0.7.0&n=Nightly%20sensors&i=PyraImpute:0.2034:30000:2;PyraDetect:0.2054:30000:2
```

Any code can go inside, with or without Panelary. The [Pyra models](pyra/index.md) get a
line each, and everything else shares one line.

## How to read it

**CPU time** is the time of all cores together. Two cores that work for one second make
two seconds.

**The last sentence is arithmetic on prices.** One hour of the GPU costs as much as about
40 hours of one core, so the GPU has a fortieth of the time. It does not say that a GPU
would be slower, and nothing runs on one. Some jobs do finish in that time. For those the
GPU is cheaper, if you can keep it busy.

**The cost is a rental price, not your bill.** A core of your laptop is not a core in the
cloud. It may be faster or slower, and you have already paid for it. A rented machine also
costs money while it starts, loads data and waits.

## Your own prices

The defaults are the default rate card of [nogpu.ai](https://nogpu.ai): $0.085 for a CPU
core-hour, and $3.36 for an hour of an NVIDIA A100. Put in what you pay:

```python
with pn.receipt(cpu_rate=0.04, gpu_rate=1.80):
    filled = pn.pyra.impute(gappy)
```

## The link

The link opens the same receipt as a page on nogpu.ai, where you can change the prices or
pass it on. **Panelary sends nothing.** The numbers stand in the link after the `#`, a part
that browsers do not send to the server. The link holds the title, the times, the date, the
Panelary version, and the name, rows and columns of each model. It holds no data, and no
prices.

## Without printing

```python
with pn.receipt(show=False) as r:
    filled = pn.pyra.impute(gappy)

r.cpu_seconds, r.cost, r.gpu_seconds   # seconds, dollars, seconds
r.items                                # one entry per model
r.link
```

`str(r)` is the printed text.

## What it does not see

- **Work in other processes**, such as `joblib` workers. It counts the threads of this one.
- **Work on a GPU.** Only the processor time around it shows up.
- **Who else was busy.** Other threads of the same program count too. Models that run at
  the same moment share that time in equal parts.
- **Very short work.** On Windows the clock can move in steps of 16 milliseconds.
- **How good the result is.** For that, see the comparisons on [nogpu.ai](https://nogpu.ai).

If the block raises an error, nothing is printed and the error goes on as usual.
