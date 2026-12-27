<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 65: Simulate Only What Happens

A simulation with a clock updates every neuron in every time step, also those that receive nothing.
`EventDrivenSimulator` keeps a queue of the spikes that are on their way and updates a neuron only when
one of them arrives. Between two arrivals the membrane potential decays along a known curve, so nothing
is lost by not looking.

The examples build on one another; run them in order. Times are in milliseconds.

## 1. When does it pay?

A clock makes one update for each neuron and step. Events make one for each spike and each of its
connections:

```python
print("  neurons  spikes per neuron and step  connections   clock      events")
for neurons, activity, connections in (
    (1_000, 0.5, 100), (10_000, 0.01, 100), (100_000, 0.001, 100), (100_000, 0.001, 1000),
    (1_000_000, 0.0001, 1000),
):
    events = neurons * activity * connections
    print(f"{neurons:9,}{activity:22}{connections:19}{neurons:12,}{events:12,.0f}")
```

```text
  neurons  spikes per neuron and step  connections   clock      events
    1,000                   0.5                100       1,000      50,000
   10,000                  0.01                100      10,000      10,000
  100,000                 0.001                100     100,000      10,000
  100,000                 0.001               1000     100,000     100,000
1,000,000                0.0001               1000   1,000,000     100,000
```

What counts is the activity times the connections of a neuron: below 1 there are fewer events than
updates. The number of neurons does not matter for the comparison. Fewer updates are not the same as
less time: one event passes through a queue in Python and costs far more than one element of an array.
Measure both with your network before you choose.

## 2. A neuron between two inputs

A connection is a source, a target, a weight and a delay. Neuron 0 drives neuron 1, and two spikes are
put in from outside:

```python
import math
from sc_neurocore.event_driven import EventDrivenSimulator

sim = EventDrivenSimulator(
    n_neurons=2, connectivity=[(0, 1, 0.6, 1.0)], threshold=1.0, tau_mem=20.0
)
sim.inject_spikes([(0.0, 0), (10.0, 0)])
spikes, stats = sim.run(duration=10.5)
print(f"after the first input, at 1 ms: {sim.membrane_potential[1]:.4f}")
spikes, stats = sim.run(duration=20.0)
print(f"after the second, at 11 ms:     {sim.membrane_potential[1]:.4f}")
print(f"by hand:                        {0.6 * math.exp(-10 / 20) + 0.6:.4f}")
```

```text
after the first input, at 1 ms: 0.6000
after the second, at 11 ms:     0.9639
by hand:                        0.9639
```

The potential is that of the last update; it is not decayed to the end of the run. `run` counts time
from 0 and goes on where the last call stopped, and events that are due later wait in the queue.

An injected spike sends events along the connections of its neuron. It is not in the list of spikes that
`run` returns, which holds only the spikes that the simulation produced. To drive a neuron itself, add
to its potential:

```python
sim.reset()
sim.inject_current([(0.0, 0, 0.7), (1.0, 0, 0.7)])
spikes, stats = sim.run(duration=20.0)
print(spikes)
```

```text
[(1.0, 0)]
```

The neuron fires at the second push. Its spike reaches neuron 1 a millisecond later and is too weak to
make it fire. `reset` was needed because an event cannot lie before the last one that was processed.

## 3. A larger network

```python
import numpy as np

rng = np.random.default_rng(42)
neurons, connections = 10_000, 100_000
sources, targets = rng.integers(0, neurons, (2, connections)).tolist()
delays = rng.uniform(0.5, 5.0, connections).tolist()

for weight in (0.05, 0.6):
    sim = EventDrivenSimulator(neurons, [
        (source, target, weight, delay) for source, target, delay in zip(sources, targets, delays)
    ])
    sim.inject_spikes([(0.0, neuron) for neuron in range(100)])
    spikes, stats = sim.run(duration=20.0)
    print(f"weight {weight}: {len(spikes)} spikes, {stats.total_events_processed} events, "
          f"{neurons * 20 / stats.total_events_processed:.1f} clocked updates for each event")
```

```text
weight 0.05: 0 spikes, 1008 events, 198.4 clocked updates for each event
weight 0.6: 11883 spikes, 43231 events, 4.6 clocked updates for each event
```

With small weights the first wave dies out: no neuron gets enough inputs at nearly the same time. With
large weights the activity spreads through the network, and little is saved. `stats.summary()`
gives the same ratio under the name `est. speedup`; it compares numbers of updates with a clock of 1 ms
and says nothing about the running time.

## 4. What happens for each event

1. The earliest time is taken from the queue with everything that arrives at exactly that time. The
   weights for one neuron are added up.
2. A neuron that fired less than `refractory` ms ago ignores the input.
3. The potential decays from its last update to now, and the input is added:
   `v = v_rest + (v - v_rest) * exp(-(now - last_update) / tau_mem) + input`.
4. A neuron at or above `threshold` fires, returns to `v_reset`, and its connections put new events into
   the queue, each at its own delay.

The result does not depend on a step size, because there is none.

## 5. The same idea in hardware

| Module in `hdl` | What it does |
|-----------------|--------------|
| `sc_aer_encoder.v` | sends the number of one waiting neuron in each clock, the lowest first |
| `sc_aer_router.v` | looks up the targets and weights of a neuron and sends one of them after the other |
| `sc_event_neuron.v` | adds a weight when an event arrives, and leaks at a fixed interval |

The encoder keeps one bit for each neuron: a neuron that fires again before its number is sent is sent
once. The leak counter and the comparison with the threshold run in every clock, also without events, so
silence does not make the circuit free. [Synthesis results](../hardware/SYNTHESIS_RESULTS.md) lists the
size of the modules; no power measurement of them exists.

## Further reading

- [Event-driven simulation](../api/event_driven.md) lists the parameters.
- [Tutorial 50: AER Communication](50_aer_communication.md) sends spikes as addresses.
- R. Brette et al.: Simulation of networks of spiking neurons: a review of tools and strategies.
  Journal of Computational Neuroscience 23, 349–398, 2007.
- K. A. Boahen: Point-to-point connectivity between neuromorphic chips using address events.
  IEEE Transactions on Circuits and Systems II 47, 416–434, 2000.
