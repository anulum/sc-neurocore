<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 11: Networks of Several Populations

This tutorial joins populations of spiking neurons: an excitatory and an inhibitory one, two
different neuron models, and two areas with a conduction delay. Each step prints what the
connection changes.

The examples build on one another; run them in order. All times are in steps of 1 ms.

## 1. One population with a random drive

Each neuron receives random input spikes. The monitor records its answers:

```python
import numpy as np
from sc_neurocore import StochasticLIFNeuron
from sc_neurocore.network import Network, PoissonInput, Population, Projection, SpikeMonitor

def drive(seed):
    """Random input for 80 neurons."""
    return PoissonInput(n=80, rate_hz=400.0, weight=0.2, seed=seed)

def neurons(n):
    """LIF neurons that rest for two steps after a spike."""
    return Population(StochasticLIFNeuron, n=n, params={"refractory_period": 2})

excitatory = neurons(80)
monitor = SpikeMonitor(excitatory)
Network(excitatory, drive(1), monitor).run(2.0, backend="python")
print(f"{monitor.count / 80 / 2.0:.0f} spikes per second and neuron")
```

```text
47 spikes per second and neuron
```

## 2. Add inhibition

Twenty inhibitory neurons listen to the excitatory ones and answer with a negative weight. The
population then fires less for the same input:

```python
def circuit(inhibition):
    """Mean rates of both populations for a given inhibitory weight."""
    excitatory, inhibitory = neurons(80), neurons(20)
    monitors = [SpikeMonitor(excitatory), SpikeMonitor(inhibitory)]
    network = Network(
        excitatory,
        inhibitory,
        Projection(excitatory, inhibitory, weight=0.3, probability=0.2, seed=1),
        Projection(inhibitory, excitatory, weight=-inhibition, probability=0.2, seed=2),
        drive(1),
        *monitors,
    )
    network.run(2.0, backend="python")
    return [monitor.count / monitor.population.n / 2.0 for monitor in monitors]

for inhibition in (0.0, 0.2, 1.0):
    e_rate, i_rate = circuit(inhibition)
    print(f"inhibition {inhibition}: excitatory {e_rate:.0f} Hz, inhibitory {i_rate:.0f} Hz")
```

```text
inhibition 0.0: excitatory 47 Hz, inhibitory 123 Hz
inhibition 0.2: excitatory 19 Hz, inhibitory 52 Hz
inhibition 1.0: excitatory 11 Hz, inhibitory 24 Hz
```

A `PoissonInput` without a target drives the population that was added first. Set its attribute
`target` to choose another.

## 3. Two neuron models

Populations of different models connect in the same way. Here ten Izhikevich neurons with a
constant current drive twenty LIF neurons:

```python
from sc_neurocore import SCIzhikevichNeuron
from sc_neurocore.network import StepCurrent

detailed = Population(SCIzhikevichNeuron, n=10)
simple = neurons(20)
monitors = [SpikeMonitor(detailed), SpikeMonitor(simple)]
Network(
    detailed,
    simple,
    Projection(detailed, simple, weight=0.15),
    StepCurrent(onset=200, offset=800, amplitude=10.0),
    *monitors,
).run(1.0, backend="python")
for name, monitor in zip(("Izhikevich", "LIF"), monitors, strict=True):
    times = monitor.spike_times
    print(f"{name}: {monitor.count} spikes between step {times.min()} and {times.max()}")
```

```text
Izhikevich: 140 spikes between step 204 and 780
LIF: 280 spikes between step 205 and 781
```

## 4. Two areas with a delay

The delay of a projection is counted in steps. The second area answers that much later:

```python
def first_answer(delay):
    """Step of the first spike in the second area."""
    first, second = neurons(10), neurons(10)
    monitor = SpikeMonitor(second)
    Network(
        first,
        second,
        Projection(first, second, weight=0.2, delay=delay),
        StepCurrent(onset=0, offset=100, amplitude=0.3),
        monitor,
    ).run(0.1, backend="python")
    return monitor.spike_times.min()

print({delay: int(first_answer(delay)) for delay in (0, 5, 20)})
```

```text
{0: 4, 5: 9, 20: 24}
```

## 5. Describe the activity

`firing_rate` and `cv_isi` take the train of one neuron. The coefficient of variation of its
intervals is 0 for a clock and about 1 for a Poisson process:

```python
from sc_neurocore.analysis import cv_isi, firing_rate

population = neurons(80)
monitor = SpikeMonitor(population)
Network(population, drive(1), monitor).run(2.0, backend="python")
trains = np.zeros((80, 2000), dtype=np.int8)
for neuron, times in monitor.spike_trains.items():
    trains[neuron, times] = 1
rates = [firing_rate(train, dt=0.001) for train in trains]
variation = [cv_isi(train, dt=0.001) for train in trains]
print(f"rate {np.mean(rates):.0f} Hz, variation of the intervals {np.nanmean(variation):.2f}")
```

```text
rate 47 Hz, variation of the intervals 0.37
```

## 6. A published circuit

For a cortical column with the eight populations and the connection probabilities of Potjans and
Diesmann (2014) use `CorticalColumn`; see [Tutorial 24](24_biological_circuits.md). The network of
[Tutorial 06](06_brunel_network_translation.md) has two populations whose balance decides between
regular and irregular activity.

## Further reading

- [API: Network](../api/network.md)
- [Tutorial 28: Learning Rules](28_learning_rules.md)
