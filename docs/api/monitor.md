# Monitors & Stimulus Sources

**Modules:** `sc_neurocore.network.monitor`, `sc_neurocore.network.stimulus`
**Source:** `src/sc_neurocore/network/monitor.py`, `src/sc_neurocore/network/stimulus.py`

This page covers the **recording side** (`SpikeMonitor`, `StateMonitor`,
`RateMonitor`) and the **stimulus side** (`TimedArray`, `PoissonInput`,
`StepCurrent`) of the network simulation engine. The orchestrator that
drives them lives in [`api/network.md`](network.md).

---

## 1. Where these classes fit in the simulation loop

Each timestep the network executes:

```text
zero population currents
─► apply_stimuli(t, dt)              ← stimulus.get_current(t [, dt])
─► apply_projections(last_spikes)
─► step populations → spike vectors
─► record(pop, spikes, t, dt)        ← monitors observe here
─► update_plasticity
```

`apply_stimuli` walks `network.stimuli` and calls `get_current(t)` (or
`get_current(t, dt)` for the time-aware variants), adds the result to the
target population's current accumulator. `record` walks each monitor list
and forwards spikes/state to whichever monitors target each population.

Monitors are **passive observers** — they never alter dynamics. Stimuli
are **active sources** — they inject current. Both are accepted by
`Network(*objects)`.

Each monitor and stimulus carries a `target: Population | None` attribute.
A stimulus with `target=None` drives the first population. For monitors, the population is set in the constructor
and is required.

---

## 2. `SpikeMonitor`

```pyi
# sc_neurocore.network.monitor
class SpikeMonitor:
    def __init__(self, population: Population, label: str | None = None) -> None: ...
```

Records `(neuron_id, timestep)` events from a population. Two ingestion
paths so the same monitor works for both Python and Rust backends:

| Method | Caller | Input |
|--------|--------|-------|
| `record(spikes, t_step)` | Python backend (`Network._record`) | binary spike vector `np.ndarray[int8]` shape `(n,)` |
| `record_event(neuron_id, t_step)` | Rust backend (`Network._run_rust`) | one decoded `(int, int)` event per spike |

`record` calls `np.nonzero` on the spike vector, then appends each
`(int, int)` pair. `record_event` appends directly. Internal storage is
two parallel Python lists `_neuron_ids: list[int]` and
`_timesteps: list[int]` — kept as lists rather than numpy arrays because
appends to numpy arrays are O(n).

### 2.1 Read-out helpers

| Property/method | Returns | What it does |
|-----------------|---------|--------------|
| `spike_times` | `np.ndarray[int64]` length=`count` | every spike's timestep |
| `spike_trains` | `dict[int, np.ndarray[int64]]` | per-neuron sorted timestep arrays |
| `count` | `int` | total spikes recorded |
| `raster_data()` | `(times: ndarray, ids: ndarray)` | tuple ready for `plt.plot(times, ids, '.')` |
| `firing_rates(n_steps, dt)` | `np.ndarray[n]` Hz | mean rate per neuron over `n_steps × dt` seconds |
| `isi(neuron)` | `np.ndarray[int64]` | inter-spike intervals (timestep units) for one neuron |
| `cross_correlation(i, j, max_lag=50, n_steps=None)` | `(corr, lags)` | delegates to `sc_neurocore.analysis.spike_stats.cross_correlation` |

`spike_trains` builds the dict each call (no caching) — for very long
recordings cache the result.

`firing_rates` divides total spikes by simulation **duration in seconds**
(`n_steps × dt`). Returns Hz per neuron with no smoothing — a sharp
quantity for short runs.

`isi(neuron)` returns differences in **timestep units**, not seconds.
Multiply by `dt` to convert.

`cross_correlation(i, j)` builds binary spike vectors over all steps the monitor
observed, or over `n_steps`, hands them to the analysis backend, and returns
`(correlation, lags)` arrays of length `2 × max_lag + 1`. An empty train of
either neuron gives zeros. The analysis package ships only in a source checkout.

### 2.2 Example

```python
from sc_neurocore.network import (
    Network, Population, Projection, SpikeMonitor, PoissonInput
)

pop = Population("LapicqueNeuron", n=200)
proj = Projection(pop, pop, weight=0.05, probability=0.2, seed=7)
stim = PoissonInput(n=200, rate_hz=500.0, weight=2.0, seed=11)
mon = SpikeMonitor(pop)

net = Network(pop, proj, stim, mon, seed=1)
net.run(duration=0.2, dt=0.001, backend="python")

# Inspect
print(mon.count, "spikes")               # 782
times, ids = mon.raster_data()
rates_hz = mon.firing_rates(n_steps=200, dt=0.001)
print(rates_hz.mean(), "Hz mean")
```

---

## 3. `StateMonitor`

```pyi
# sc_neurocore.network.monitor
class StateMonitor:
    def __init__(
        self,
        population: Population,
        variables: list[str] | None = None,  # default ["v"]
        record: list[int] | None = None,  # default = all neurons
    ) -> None: ...
```

Captures snapshots of named state variables every time the network calls
`monitor.snapshot(t_step)` (once per timestep for each attached population).

`variables` lists state names to record. The monitor reads them by calling
`population.get_states()`, which itself uses (in order):

1. `neurons[0].get_state()` if defined
2. `__dataclass_fields__` if the neuron is a dataclass (excluding `dt`)
3. fall back to `["v"]`

`record` optionally subsets which neurons to record (saves memory for
large populations when only a few neurons matter).

### 3.1 Read-out

| Property | Returns | Shape |
|----------|---------|-------|
| `traces` | `dict[str, np.ndarray]` keyed by variable name | `(n_steps, n_recorded)` per variable |
| `t` | `np.ndarray[int64]` | timestep array, same length as first dim of `traces[v]` |

If `record` is set, the second axis has length `len(record)`; otherwise it
matches `population.n`.

### 3.2 Example

```python
from sc_neurocore.network import StateMonitor

mon = StateMonitor(pop, variables=["v"], record=[0, 50, 100, 150, 199])
net = Network(pop, proj, stim, mon, seed=1)
net.run(0.5, dt=0.001)

import matplotlib.pyplot as plt
for i in range(5):
    plt.plot(mon.t * 0.001, mon.traces["v"][:, i], label=f"neuron {[0,50,100,150,199][i]}")
plt.xlabel("time (s)"); plt.ylabel("V (a.u.)"); plt.legend()
```

---

## 4. `RateMonitor`

```pyi
# sc_neurocore.network.monitor
class RateMonitor:
    def __init__(self, population: Population, bin_ms: int = 10) -> None: ...
```

Bins spike counts into fixed-duration windows and converts to per-bin
mean firing rate (Hz averaged over the population).

Internally each call to `record(spikes, t_step, dt)` accumulates
`int(spikes.sum())` and increments a step counter. When the counter
reaches the number of whole steps in `bin_ms`, at least one, the bin is
flushed: the count is appended to `_spike_counts`, the timestep to
`_bin_edges`, both internal counters reset.

### 4.1 Output

| Property | Returns | Note |
|----------|---------|------|
| `rate` | `np.ndarray[float64]` Hz per bin | `count / (covered_seconds × population.n)` |
| `t` | `np.ndarray[int64]` | timestep edges where each bin flushed |

Empty `rate` is returned as `np.array([], dtype=float64)` if `n_steps` is
shorter than one bin.

### 4.2 Bin-edge discretisation

A bin holds the whole number of steps nearest below `bin_ms`, and its rate divides by the
time that these steps cover. At `dt = 0.003`, `bin_ms = 10` gives a bin of 9 ms; at
`dt = 0.01`, `bin_ms = 1` gives a bin of one step, 10 ms.

The last incomplete bin is **dropped** if the simulation ends mid-window.

---

## 5. `TimedArray` — pre-computed time-varying current

```pyi
# sc_neurocore.network.stimulus
class TimedArray:
    def __init__(
        self,
        values: np.ndarray | list[float],
        dt: float = 0.001,
    ) -> None: ...
```

Holds a 1-D array of scalar currents. `get_current(t_step)` returns
`values[min(t_step, len(values) - 1)]`. Past the end of the array the
last value is held forever — this matches Brian2's `TimedArray` clamp
semantics.

`dt` is informational only at present (the network does not resample the
stimulus to its own `dt`); callers must ensure `values` was built at the
network's `dt`.

```python
import numpy as np

from sc_neurocore.network import TimedArray

ramp = TimedArray(np.linspace(0, 1.0, 1000), dt=0.001)
ramp.target = pop  # 1-second linear ramp into pop
```

---

## 6. `PoissonInput` — random Poisson spike train

```pyi
# sc_neurocore.network.stimulus
class PoissonInput:
    def __init__(
        self,
        n: int,
        rate_hz: float,
        weight: float,
        dt: float = 0.001,
        seed: int = 42,
        sources: int = 1,
    ) -> None: ...
```

Each call to `get_current(t_step, dt=None)` draws the spikes of `sources`
independent sources for each of the `n` neurons. A source spikes with the
probability `rate_hz × dt`. The call returns the number of spikes times
`weight`, one current for each neuron. A network passes the timestep of its
run; without one the `dt` of the construction is used.

The internal RNG is a `np.random.default_rng(seed)` — runs are
deterministic when seeds are pinned.

```python
# 80 Hz mean, weight 0.5, 100 inputs, deterministic
stim = PoissonInput(n=100, rate_hz=80.0, weight=0.5, dt=0.001, seed=11)
stim.target = pop
```

A source can spike at most once in a step. A rate above `1 / dt` raises
`ValueError`; for a high total rate take many sources of a low one (§9.2).

---

## 7. `StepCurrent` — rectangular pulse

```pyi
# sc_neurocore.network.stimulus
class StepCurrent:
    def __init__(self, onset: int, offset: int, amplitude: float) -> None: ...
```

Returns `amplitude` if `onset ≤ t_step < offset`, else `0.0`. Onset is
inclusive, offset exclusive. `get_current(t_step, dt=0.001)` ignores `dt`
because the gate is purely on `t_step`.

```python
from sc_neurocore.network import StepCurrent

pulse = StepCurrent(onset=100, offset=200, amplitude=2.0)
pulse.target = pop  # injects 2.0 from step 100 (incl) to 200 (excl)
```

For sub-step or negative-amplitude shapes, build a `TimedArray` instead.

---

## 8. Performance — recording overhead

Measured on an Intel i5-11600K with Python 3.12.3 and the
network from `api/network.md` §11 (n=500 LapicqueNeuron,
recurrent random p=0.2, Poisson 500 Hz w=2.0, 200 steps @ dt=1 ms,
3-run median).

| Configuration | Median wall | Δ vs baseline |
|---------------|------------:|--------------:|
| baseline (no monitors) | 203.8 ms | — |
| `+ SpikeMonitor` | 239.3 ms | +35.5 ms (+17 %) |
| `+ StateMonitor(['v'])` | 322.8 ms | +119.0 ms (+58 %) |
| `+ RateMonitor(bin_ms=10)` | 238.8 ms | +35.0 ms (+17 %) |
| `+ all three` | 296.2 ms | +92.4 ms (+45 %) |

Observations:

- **`StateMonitor` is the most expensive** because every step it copies
  the full state-variable array (default `population.n` entries) into a
  Python list. For large populations, set `record=[indices]` to a small
  subset.
- **`SpikeMonitor` cost is sparse-driven** — it appends one Python
  `(int, int)` per spike via `np.nonzero` + a Python loop. For high
  firing rates (>100 Hz × n>1000) it dominates.
- **`RateMonitor` cost is constant per step** — one `spikes.sum()` and a
  step counter increment. Bin size doesn't affect per-step cost,
  only the total number of flushes.

### 8.1 Monitors and the Rust backend

The Rust runner returns its spikes at the end of the run, and the network hands
each one to `SpikeMonitor.record_event`. `StateMonitor` and `RateMonitor` need
every step: with one of them attached, `backend="auto"` runs in Python and
`backend="rust"` raises `NotImplementedError`.

---

## 9. Known limits

### 9.1 `TimedArray.dt` has no effect

The network never resamples `values`: step `t` reads `values[t]` at every `dt`. An array
built for `dt=0.0005` in a network at `dt=0.001` therefore plays at half its speed.

### 9.2 A source of `PoissonInput` spikes at most once per step

The mean of the spikes is `sources × rate_hz × dt`, their variance smaller by the factor
`1 − rate_hz × dt`. Below 0.1 the difference from a Poisson process is small. At
`rate_hz × dt = 1` nothing is random any more: one source gives a spike in every step.

```python
# 1,000 spikes per second for each neuron, close to a Poisson process
drive = PoissonInput(n=100, rate_hz=1.0, weight=0.1, sources=1000)
```

### 9.3 `RateMonitor` drops the last incomplete bin

The spikes after the last full bin are not reported. Run a multiple of `bin_ms` to keep
all of them.

### 9.4 No `StateMonitor` or `RateMonitor` in Rust

The Rust runner exports spikes and final voltages, no trace of each step.

---

## 10. Tests

```bash
PYTHONPATH=src python3 -m pytest tests/test_network_monitors_stimulus_*.py \
    tests/test_network_basic_monitors.py tests/test_network_monitor_edges.py -q
```

The files cover each monitor and stimulus on its own, with empty recordings, bounds and
refused arguments. `tests/test_network_rust_dispatch_fidelity.py` compares the recordings of
the Rust and Python backends, and `tests/test_cross_correlation_overlap_and_monitor_window.py`
covers the correlation window.

---

## 11. References

- Brian 2 monitor API (semantic ancestor): Stimberg M., Brette R., Goodman D. F. M.
  "Brian 2, an intuitive and efficient neural simulator." *eLife* 8:e47314 (2019).
- NEST recording devices (semantic ancestor): Eppler J. M. *et al.* "PyNEST."
  *Front Neuroinform* 2:12 (2008).
- Cross-correlogram method: Perkel D. H., Gerstein G. L., Moore G. P.
  "Neuronal Spike Trains and Stochastic Point Processes. II. Simultaneous
  Spike Trains." *Biophysical Journal* 7:419-440 (1967).

Internal:

- Network orchestrator: [`api/network.md`](network.md)
- Spike-train statistics backend: [`api/analysis.md`](analysis.md)

---

## 12. Auto-rendered API

::: sc_neurocore.network.monitor
    options:
      show_root_heading: true
      show_source: true
      members:
        - SpikeMonitor
        - StateMonitor
        - RateMonitor

::: sc_neurocore.network.stimulus
    options:
      show_root_heading: true
      show_source: true
      members:
        - TimedArray
        - PoissonInput
        - StepCurrent
