<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 42: Spike-Level Debugging

When your SNN gives wrong answers, the spike debugger tells you where
and why. Record full execution traces, compare two runs, find the first
divergence point, and trace causal spike chains backward through time.

## Why Spike-Level Debugging

Standard debugging (print loss, check gradients) tells you *that*
training isn't working. Spike debugging tells you *why*:

| Symptom | Standard Debug | Spike Debug |
|---------|---------------|-------------|
| Loss doesn't decrease | "Gradients are small" | "Layer 2 is dead: 90% neurons never fire" |
| Accuracy plateaus | "Try different LR" | "Neurons 34-67 have identical spike patterns" |
| Hardware mismatch | "Output differs" | "First divergence at t=142, neuron 7, dV=0.003" |

## 1. Record an Execution Trace

```python
from sc_neurocore.debug import SpikeTracer
from sc_neurocore.network.population import Population
from sc_neurocore.network.network import Network
from sc_neurocore.network.stimulus import PoissonInput
from sc_neurocore.network.monitor import SpikeMonitor
from sc_neurocore.neurons.models.hodgkin_huxley import HodgkinHuxleyNeuron

pop = Population(HodgkinHuxleyNeuron, n=10, label="hh")
drive = PoissonInput(n=10, rate_hz=200.0, weight=8.0, dt=0.001, seed=42)
net = Network(pop, drive, SpikeMonitor(pop))

tracer = SpikeTracer(net)
trace = tracer.run(duration=0.05, dt=0.001)
print(f"{trace.n_neurons} neurons, {trace.n_steps} steps, {trace.spike_count} spikes")
```

The trace records every neuron's membrane voltage, input current, and
spike times at every timestep.

## 2. Inspect a Single Neuron

```python
nt = trace.neuron_trace(0)
print(f"Neuron 0: {len(nt['spike_times'])} spikes")
print(f"  Voltage range: [{nt['voltages'].min():.1f}, {nt['voltages'].max():.1f}]")
print(f"  Mean input current: {nt['currents'].mean():.2f}")
```

## 3. Find Divergence Between Two Runs

Compare Python vs Verilog, or float32 vs Q8.8:

```python
from sc_neurocore.debug import find_divergence

pop2 = Population(HodgkinHuxleyNeuron, n=10, label="hh2")
net2 = Network(
    pop2,
    PoissonInput(n=10, rate_hz=200.0, weight=8.0, dt=0.001, seed=99),
    SpikeMonitor(pop2),
)
trace2 = SpikeTracer(net2).run(duration=0.05, dt=0.001)

div = find_divergence(trace, trace2)
if div:
    print(f"First divergence at t={div.timestep}, neuron={div.neuron_id}")
    print(f"  Voltage diff: {div.voltage_diff:.6f}")
```

## 4. Trace Causal Chain

Why did a neuron fire? The trace holds the connections of the network, so the chain
lists the spikes that reached the neuron, and the spikes behind those, the latest
first. Here four neurons with their own input drive two others, and a spike takes two
steps longer than it has to:

```python
from sc_neurocore.debug import causal_chain
from sc_neurocore.network.projection import Projection

source = Population("LapicqueNeuron", 4, params={"tau": 5.0, "dt": 1.0}, label="source")
target = Population("LapicqueNeuron", 2, params={"tau": 9.0, "dt": 1.0}, label="target")
net3 = Network(
    source,
    target,
    Projection(source, target, weight=8.0, probability=0.5, delay=2.0, seed=5),
    PoissonInput(n=4, rate_hz=200.0, weight=8.0, dt=0.001, seed=42),
)
trace3 = SpikeTracer(net3).run(duration=0.05, dt=0.001)

neuron = 4  # the first one of the target population
spike_t = trace3.spike_times(neuron)
if len(spike_t) > 0:
    for e in causal_chain(trace3, neuron_id=neuron, timestep=int(spike_t[0]), max_depth=8):
        print(f"t={e.timestep}, neuron={e.neuron_id}, I={e.input_current:.2f}")
```

A trace without `connections`, for example one read from hardware, gives every
earlier spike instead.

## Use Cases

| Scenario | Tool |
|----------|------|
| ANN-to-SNN conversion divergence | `find_divergence()` |
| Hardware verification (Python vs Verilog) | `find_divergence()` |
| Dead/saturated neuron diagnosis | `neuron_trace()` |
| Unexpected firing patterns | `causal_chain()` |
| Q8.8 precision analysis | `find_divergence()` |

## References

- Brette et al. (2007). "Simulation of networks of spiking neurons:
  A review of tools and strategies." J. Comp. Neurosci.
