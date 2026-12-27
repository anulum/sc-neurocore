<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 31: Build and Run a Network

A network consists of populations of equal neurons, projections that connect them, inputs, and monitors that
record. `sc_neurocore.network` puts them together and runs them step by step.

| Class | What it is |
|-------|------------|
| `Population` | a number of neurons of one model |
| `Projection` | weighted connections from one population to another, or to itself |
| `PoissonInput`, `StepCurrent`, `TimedArray` | a current from outside |
| `SpikeMonitor`, `RateMonitor`, `StateMonitor` | a recording |
| `Network` | all of them, with a clock |

The examples build on one another; run them in order.

## 1. Excitation and inhibition

Every model of `sc_neurocore.neurons.models` can form a population. Here it is a simple leaky neuron, which
integrates one step of 1 ms at a time:

```python
import numpy as np
from sc_neurocore.network import Network, PoissonInput, Population, Projection, SpikeMonitor


def build(inhibition):
    exc = Population("SCLapicqueLIFNeuron", n=80, label="excitatory")
    inh = Population("SCLapicqueLIFNeuron", n=20, label="inhibitory")
    drive = PoissonInput(n=80, rate_hz=200.0, weight=8.0, seed=1)
    drive.target = exc
    parts = [
        exc, inh, drive,
        Projection(exc, inh, weight=2.0, probability=0.3, seed=2),
        Projection(inh, exc, weight=-inhibition, probability=0.3, seed=3),
        SpikeMonitor(exc), SpikeMonitor(inh),
    ]
    return Network(*parts)


for inhibition in (0.0, 5.0):
    network = build(inhibition)
    network.run(duration=0.5, dt=0.001)
    counts = [monitor.count for monitor in network.spike_monitors]
    print(f"inhibition {inhibition}: excitatory {counts[0]} spikes, inhibitory {counts[1]}")
```

```text
inhibition 0.0: excitatory 2055 spikes, inhibitory 916
inhibition 5.0: excitatory 946 spikes, inhibitory 285
```

- A weight is a current that the target gets in the step after the spike, in the unit of its model. Whether 2.0
  is much or little depends on the model.
- `target` names the population an input acts on. Without it the input goes to the first population of the network.
- `run` refuses an input or a projection of a population that is not in the network.
- `run` can be called again and goes on where it stopped. A different `dt` is refused then.

`dt` is the clock of the network: it sets the number of steps and the probability of an input spike. It is not
handed to the neurons; each model integrates its own step, which you set with `params`.

## 2. Who is connected with whom?

`probability` connects each pair by chance, and `topology="all_to_all"` connects all. For other patterns build the
connections first and hand them over:

```python
from sc_neurocore.network import (
    grid_topology, random_connectivity, ring_topology, scale_free, small_world,
)

patterns = {
    "random": random_connectivity(80, 80, p=0.05, weight=0.5),
    "ring": ring_topology(n=80, k=2, weight=0.5),
    "small world": small_world(n=80, k=4, p_rewire=0.1, weight=0.5, seed=42),
    "scale free": scale_free(n=80, m=2, weight=0.5, seed=42),
    "grid": grid_topology(rows_count=10, cols_count=8, radius=1, weight=0.5),
}
for name, (starts, targets, weights) in patterns.items():
    degrees = np.diff(starts)
    print(f"{name:12}{len(targets):4} connections, from {degrees.min()} to {degrees.max()} for each neuron")

exc = network.populations[0]
ring = Projection(exc, exc, weight=0.5, topology=patterns["ring"])
print("synapses of the projection:", ring.n_synapses)
```

```text
random       315 connections, from 0 to 11 for each neuron
ring         320 connections, from 4 to 4 for each neuron
small world  320 connections, from 3 to 6 for each neuron
scale free   312 connections, from 1 to 17 for each neuron
grid         536 connections, from 3 to 8 for each neuron
synapses of the projection: 320
```

The three arrays are the usual compressed rows: the connections of neuron `i` are the entries from `starts[i]` to
`starts[i + 1]`. The weights come from the arrays, and the argument `weight` of the projection is not used then. A
random pattern of a population with itself may connect a neuron to itself.

`delay` holds the spikes back for a number of steps, one for the projection or one for each connection.

## 3. Inputs and recordings

```python
from sc_neurocore.network import RateMonitor, StateMonitor, StepCurrent, TimedArray

cells = Population("SCLapicqueLIFNeuron", n=2)
step = StepCurrent(onset=20, offset=60, amplitude=2.0)  # numbers of steps, not seconds
step.target = cells
slope = TimedArray(np.linspace(0.0, 1.0, 80))
slope.target = cells
potential, spikes, rate = StateMonitor(cells, record=[0]), SpikeMonitor(cells), RateMonitor(cells, bin_ms=20)

Network(cells, step, slope, potential, spikes, rate).run(duration=0.08, dt=0.001)
print("steps with a spike:", spikes.spike_trains[0])
print("largest potential after a step:", potential.traces["v"].max().round(2))
print("rate in bins of 20 ms:", rate.rate, "spikes per second")
```

```text
steps with a spike: [30 41 51]
largest potential after a step: 0.97
rate in bins of 20 ms: [  0.  50. 100.   0.] spikes per second
```

`TimedArray` keeps its last value when it is shorter than the run. With two dimensions it holds one row for each step
and one column for each neuron.

## 4. Weights that learn

A projection with `plasticity="stdp"` changes its weights in every step. A spike before the one of the target makes
the connection stronger, a spike after it makes it weaker, both less the longer the time between them:

```python
def pair(first, second):
    """Let two neurons fire once at the given steps and return the weight between them."""
    a, b = Population("SCLapicqueLIFNeuron", n=1), Population("SCLapicqueLIFNeuron", n=1)
    synapse = Projection(a, b, weight=0.5, topology="all_to_all", plasticity="stdp")
    inputs = []
    for population, when in ((a, first), (b, second)):
        pulse = StepCurrent(onset=when, offset=when + 1, amplitude=30.0)
        pulse.target = population
        inputs.append(pulse)
    Network(a, b, synapse, *inputs).run(duration=0.1, dt=0.001)
    return synapse.data[0]


for distance in (5, 20, -5, -20):
    print(f"target {distance:3} steps later: 0.5 -> {pair(40, 40 + distance):.4f}")
```

```text
target   5 steps later: 0.5 -> 0.5078
target  20 steps later: 0.5 -> 0.5037
target  -5 steps later: 0.5 -> 0.4907
target -20 steps later: 0.5 -> 0.4956
```

The rule changes the size of a weight: an inhibitory weight stays negative and stops at 0. Nothing limits it from
the other side. A projection from a population to itself learns in the same way. With `symmetric=True` the two weights
of a pair of neurons are averaged after each step, so such a projection does not learn who fired first.

## 5. Python, Rust or several hosts

`run` takes a `backend`:

| `backend` | What it does |
|-----------|--------------|
| `"auto"` | uses the Rust engine when it is installed and gives the same result, else Python |
| `"python"` | runs everything described here |
| `"rust"` | uses the engine or says why it cannot |
| `"mpi"` | spreads the populations over processes; see [Tutorial 36](36_mpi_distributed.md) |

```python
try:
    build(inhibition=5.0).run(duration=0.1, dt=0.001, backend="rust")
except NotImplementedError as reason:
    print(reason)
```

```text
Rust backend does not support embedded stimuli (PoissonInput); use backend='python' or backend='auto'
```

The engine takes no input objects, no neurons with parameters of their own and no models with more state than a
potential. In this version that leaves only networks in which no neuron fires, so in practice `"auto"` means
Python. For models of the engine without a network see [Tutorial 05](05_rust_engine_performance.md).

## 6. Measure the spikes

The functions of `sc_neurocore.analysis` take one value for each step, a monitor keeps the steps with a spike:

```python
from sc_neurocore.analysis import cv_isi, firing_rate

monitor = network.spike_monitors[0]
trains = np.zeros((exc.n, monitor.observed_steps), dtype=np.int8)
for neuron, times in monitor.spike_trains.items():
    trains[neuron, times] = 1

print(f"mean rate: {np.mean([firing_rate(train, dt=0.001) for train in trains]):.1f} spikes per second")
print(f"mean variation of the intervals: {np.nanmean([cv_isi(train, dt=0.001) for train in trains]):.2f}")
```

```text
mean rate: 23.6 spikes per second
mean variation of the intervals: 0.68
```

`sc_neurocore.analysis` is part of a source checkout and not of the installed package.

## Further reading

- [Network](../api/network.md) lists the parameters.
- [Tutorial 35: Model Zoo](35_model_zoo.md) has networks from the literature, ready to run.
- [Tutorial 08: Online Learning](08_online_learning_stdp.md) explains STDP, and
  [Tutorial 23](23_spike_train_analysis.md) the analysis of spike trains.
