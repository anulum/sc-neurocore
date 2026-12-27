# Tutorial 65: Event-Driven Asynchronous Simulation

Clock-driven simulation updates every neuron at every timestep — O(N)
per step regardless of activity. At 1% firing rate, 99% of compute is
wasted on idle neurons. Event-driven simulation updates only neurons
that receive events, which saves most updates in a sparse network.

This maps directly to SC-NeuroCore's event-driven FPGA RTL: the same
principle that makes software simulation fast also makes hardware
implementation power-efficient.

## The Problem

| Scale | Activity | Clock-driven ops/step | Event-driven ops/step |
|-------|----------|----------------------|----------------------|
| 1K neurons | 50% | 1,000 | ~500 |
| 10K neurons | 1% | 10,000 | ~100 |
| 100K neurons | 0.1% | 100,000 | ~100 |
| 1M neurons | 0.01% | 1,000,000 | ~100 |

The table counts updates. In the last two rows an event-driven run makes 1,000
and 10,000 times fewer of them. The running time shrinks less, because an event
in a queue costs more than one element of a vectorised update.

## Event-Driven Simulation

```python
from sc_neurocore.event_driven import EventDrivenSimulator
import numpy as np

# Define connectivity: (source, target, weight, delay_ms)
rng = np.random.default_rng(42)
n_neurons = 10000
n_synapses = 100000  # 10 connections per neuron average
connections = [
    (rng.integers(0, n_neurons), rng.integers(0, n_neurons),
     rng.uniform(0.01, 0.1), rng.uniform(0.5, 5.0))
    for _ in range(n_synapses)
]

sim = EventDrivenSimulator(
    n_neurons=n_neurons,
    connectivity=connections,
    threshold=1.0,
    tau_mem=20.0,  # membrane time constant (ms)
)

# Inject initial spikes to start activity
sim.inject_spikes([(0.0, i) for i in range(100)])  # first 100 neurons fire at t=0

# Simulate 1 second
spikes, stats = sim.run(duration=1000.0)

print(stats.summary())
# EventDriven: 0 spikes, 1004 events, queue_peak=1004, est. speedup=9960.2x
```

With these weights (0.01–0.1 against a threshold of 1.0) each neuron reached
by the first wave receives about one input, which leaks away before another
arrives, so activity stops after the 1004 events of that wave. The estimate
compares those events with one clock-driven update per neuron per millisecond.
Larger weights or denser convergence keep the network active.

## How It Works

1. **Priority queue (min-heap):** All pending events sorted by delivery
   time. Pop the earliest event each iteration.

2. **Analytical decay:** Between events, membrane voltage relaxes
   exponentially toward rest:
   `v(t) = v_rest + (v(t0) - v_rest) * exp(-(t - t0) / tau_m)`, where
   `t0` is that neuron's previous update, whether or not it has spiked.
   No need to step through intermediate timesteps. Inputs arriving within
   `refractory` ms of a spike are discarded, and events due after
   `duration` wait for the next `run`.

3. **Spike propagation:** When a neuron fires, new events are pushed
   for all postsynaptic targets at `t_fire + delay`.

4. **Idle neurons:** Never touched until they receive an event. A neuron
   that receives no input for 100 ms costs zero compute.

```text
Algorithm:
  while event_queue not empty and t < duration:
      (t, target, weight) = event_queue.pop_min()
      if t - last_spike[target] < refractory:
          continue
      v[target] = v_rest + (v[target] - v_rest) * exp(-(t - last_update[target]) / tau_m) + weight
      last_update[target] = t
      if v[target] >= threshold:
          last_spike[target] = t
          v[target] = v_reset
          for (post, w, d) in synapses[target]:
              event_queue.push((t + d, post, w))
          record_spike(target, t)
```

## Injecting Input

```python
# External spike train
sim.inject_spikes([
    (0.0, 0),    # neuron 0 at t=0
    (5.0, 1),    # neuron 1 at t=5ms
    (10.0, 2),   # neuron 2 at t=10ms
])

# Current pulses (converted to equivalent spike input)
sim.inject_current([
    (0.0, 0, 0.5),   # 0.5 nA to neuron 0 at t=0
    (1.0, 0, 0.3),   # 0.3 nA to neuron 0 at t=1ms
])
```

## FPGA: Event-Driven RTL

SC-NeuroCore's FPGA modules implement the same event-driven principle
in hardware:

| Module | Function | Benefit |
|--------|----------|---------|
| `sc_aer_encoder.v` | Emits one lowest-index pending address per clock | Each captured pending bit is served once |
| `sc_event_neuron.v` | Integrates input events and applies periodic leak | Event/leak-conditioned membrane arithmetic |
| `sc_aer_router.v` | Routes AER packets to target neurons | Traffic follows routed activity |

The encoder stores one coalesced pending bit per neuron. Clearing the served
bit wins over a simultaneous spike on that bit, and the emitted timestamp
records its service clock. Its outputs need a downstream queue that accepts
one event per clock. Current [synthesis and cycle observations](../hardware/SYNTHESIS_RESULTS.md)
cover the encoder correction.

Historical reported switching reductions versus clock-driven RTL:

| Activity Rate | Clock-Driven Toggles | Event-Driven Toggles | Reduction |
|--------------|---------------------|---------------------|-----------|
| 10% | baseline | 6.5× fewer | 85% |
| 1% | baseline | 15× fewer | 93% |
| 0.1% | baseline | 39× fewer | 97% |

The retained figures need their source-bound stimulus and toggle-count receipts
before qualifying a current implementation. The encoder observations above
measure addresses, service cycles and generic resource counts; they do not
measure power. Clocked leak counters and clock distribution remain active even
when no input spike arrives.

## When to Use Event-Driven vs Clock-Driven

**Event-driven** is better when:

- Network is large (>10K neurons)
- Activity is sparse (<5% firing rate)
- Delays are heterogeneous
- Power efficiency matters (FPGA/ASIC deployment)

**Clock-driven** is better when:

- Network is small (<1K neurons)
- Activity is dense (>20% firing rate)
- You need exact timing alignment with external signals
- Debugging (deterministic step-by-step execution)

## Integration with Studio

The Studio's E-I Network view uses clock-driven simulation (simpler
for interactive parameter exploration). For large-scale deployment,
switch to event-driven:

```python
# In the Studio, design your network on the Canvas
# Export as NIR or project JSON
# Then use event-driven simulation for production runs:

from sc_neurocore.event_driven import EventDrivenSimulator

sim = EventDrivenSimulator.from_nir("my_network.nir.json")
spikes, stats = sim.run(duration=10000.0)  # 10 seconds, no memory issues
```

## References

- Brette et al. (2007). "Simulation of networks of spiking neurons: A
  review of tools and strategies." J. Comp. Neurosci. 23(3):349-398.
- Morrison et al. (2007). "Exact subthreshold integration with
  continuous spike times in discrete-time neural network simulations."
  Neural Computation 19(1):47-79.
- Boahen (2000). "Point-to-point connectivity between neuromorphic
  chips using address events." IEEE TCAS-II 47(5):416-434.
