# Multi-Timescale SNN — Heterogeneous Synapses + Multi-Clock

A layer whose synapses each have a time constant of their own, and a network whose layers run on clocks of their own.

## HetSynLayer — Heterogeneous Synaptic Time Constants

Each synapse has its own tau, drawn from a log-normal distribution, the shape that Deng et al. (2025) found in the synaptic physiology data of the Allen Institute. Fast and slow synapses of one neuron follow fast and slow changes side by side. The constants are drawn once and not learnt.

The layer is their neuron HetSynLIF: the potential is the sum of the synaptic currents minus a reset current that starts at each spike and decays with `tau_reset`.

```text
I[i] = exp(-dt / tau[i]) * I[i] + w[i] * x[i]
J    = exp(-dt / tau_reset) * J + threshold * (spike in the step before)
v    = sum(I) - J
```

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `n_inputs` | (required) | Input dimension |
| `n_neurons` | (required) | Output dimension |
| `tau_mean` | 5.0 | Mean of the synaptic time constants (ms); they are kept between 0.5 and 100 ms |
| `tau_std` | 1.0 | Std of log(tau) for log-normal init |
| `threshold` | 1.0 | Potential at which a neuron fires, and size of the reset |
| `tau_reset` | `tau_mean` | Time constant of the reset current (ms) |

The `tau_stats` property returns `{mean, std, min, max, median}` of the tau distribution.

## MultiClockSNN — Multi-Clock Scheduling

Each layer updates every so many steps, and its currents then decay over all of them. What arrives between two updates is added up and handed over at the next one, so no spike is lost; an output goes to the next layer once. `step` and `run` return the output of the last layer at its latest update.

| Parameter | Meaning |
|-----------|---------|
| `layers` | List of HetSynLayer |
| `layer_names` | Names for each layer |
| `clock_intervals` | Steps between updates per layer (default all 1) |

Methods: `step(x, dt)`, `run(inputs, dt)`, `reset()`.

## Usage

```python
from sc_neurocore.temporal_hierarchy.multi_clock import HetSynLayer, MultiClockSNN
import numpy as np

# Fast sensory layer (tick every step)
sensory = HetSynLayer(n_inputs=32, n_neurons=64, tau_mean=2.0)

# Slow cognitive layer (tick every 10 steps)
cognitive = HetSynLayer(n_inputs=64, n_neurons=16, tau_mean=50.0)

# Multi-clock network
net = MultiClockSNN(
    layers=[sensory, cognitive],
    layer_names=["sensory", "cognitive"],
    clock_intervals=[1, 10],
)

# Run 100 timesteps
inputs = np.random.randn(100, 32)
outputs = net.run(inputs, dt=1.0)  # (100, 16)

# Check tau distribution
print(sensory.tau_stats)
```

**Reference:** Deng et al. (2025), HetSyn: Versatile Timescale Integration in Spiking Neural Networks via Heterogeneous Synapses, arXiv:2508.11644.

::: sc_neurocore.temporal_hierarchy
    options:
      show_root_heading: true
