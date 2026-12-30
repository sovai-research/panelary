# Watch a live stream: `PyraMonitor`

`PyraMonitor` learns how a stream usually behaves, then reads new rows as they
arrive and raises an alarm when the behaviour changes and stays changed. It only
ever looks back: an alarm uses the rows up to that moment, and is never revised.

To score a finished recording, use [`pn.pyra.detect`](detect.md). It sees more,
because it may look at what came after.

```bash
pip install 'panelary[pyra]'
```

## Try it here

<iframe src="https://nogpu.ai/embed/shake" title="Shake a line and see when PyraMonitor would have raised the alarm" loading="lazy" width="100%" height="830" style="border: 0"></iframe>

This is PyraMonitor itself, running in your browser. Nothing you do there is sent anywhere. [Open it on its own page](https://nogpu.ai/embed/shake).
PyraDetect and PyraImpute then repair the line: [how that works](repair.md#it-shakes).

## An example

```python
import numpy as np
from panelary.pyra import PyraMonitor

x = np.random.default_rng(1).normal(size=1000)
x[700:850] += 4                         # the level is up for 150 rows

monitor = PyraMonitor().fit(x[:400])    # the usual behaviour
for row in range(400, 1000):            # now one row at a time
    out = monitor.update(x[row : row + 1])
    if out["alarm"][0]:
        print("changed, noticed at row", row)
```

```text
changed, noticed at row 712
changed, noticed at row 858
```

Pass one row or many at a time: the answers are the same. For several channels
pass a table with one column per channel. They are watched together and share one
alarm.

## On a panel

`pn.pyra.monitor` replays the same thing over history, one entity at a time, which
is how you test it before you trust it.

```python
import polars as pl
import panelary as pn
df = pl.DataFrame({
    "machine": ["A"] * 1000 + ["B"] * 1000,
    "minute": list(range(1000)) * 2,
    "load": np.r_[np.random.default_rng(2).normal(size=1000), x],
})
out = pn.pyra.monitor(df, history=400, entity="machine", time="minute")
print(out.filter("alarm").select("machine", "minute").rows())
```

```text
[('B', 712), ('B', 858)]
```

The same rows come back with new columns:

| Column | Meaning |
|---|---|
| `alarm` | True on the row at which a change is called |
| `alarm_score` | Strength of the evidence right now. Above 1 is beyond the limit |
| `regime` | Number of the current state, from 0 |

They are null in the history rows, where nothing is watched yet. Every value
uses the past only, so you can use these columns as features. Add today's rows at
the end and run it again: the earlier answers stay as they were.

An alarm comes some rows after the change, because the change has to show first.
`regime` follows later still, `regime_delay_` rows after the alarm, once the new
state has settled. A state that comes back can get its old number, but do not
count on it.

## The settings that matter

- **`history`** (in the class: what you pass to `fit`). The stretch that shows
  the usual behaviour, at least 32 rows. More history means wider windows, which
  are steadier and slower to react. The panel default of 200 is a starting point,
  not a tuned value. A date works too: every row up to and including it.
- **`anomaly=True`** also flags single odd readings, in `anomaly` and
  `anomaly_score`. It leaves the alarms as they are. After a change it keeps
  flagging, because it still judges by the first stretch.

There is no sensitivity setting. If it rings too often, give it a longer history.
At the alarm itself `alarm_score` is only just above 1. How far it climbs in the
rows after shows how strong the change is.

After a planned change, call `fit` again on fresh rows, so that the new behaviour
becomes the usual one.

## How it works

Two windows slide along the stream, one just behind the other. The monitor
compares them in two ways: their level and spread, and how much the readings move
from row to row. Each comparison has a limit, learned from how much the history
itself wobbles. An alarm needs a comparison to rise above that limit and above
its own recent size, so that a restless stream does not ring all day. After an
alarm it stays quiet for `cooldown_` rows.

## When not to use it

- **A simple limit is enough.** If the rule is "tell me when the tank is below
  10%", write that rule. If the stream is steady and you only care about big
  jumps, compare each reading with the mean and spread of the history: it reacts
  at once, and anyone can check it. Use the monitor when the change is in the
  pattern: a small lasting shift, more spread, a different rhythm.
- **A missed change is costly.** It misses many. In a small trial at
  [nogpu.ai](https://nogpu.ai/algorithms) it found fewer of the changes than
  FOCuS, a published method, and raised far fewer false alarms. Nothing here
  guarantees a rate of false alarms: replay your own history first.
- **The behaviour drifts all the time.** The limits come from the first stretch
  and do not move.
- **The rows have gaps.** Fill them first. The monitor stops with an error on
  missing values, and the stream stays where it was.
- **You want the place of a past change.** Use `pn.pyra.change`, which reads the
  whole recording.
