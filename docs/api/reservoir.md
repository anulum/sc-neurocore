# Reservoir Computing: Spiking Reservoir Near Its Critical Weight

A reservoir is a network whose random weights stay as they are. An input stirs it, and a linear
readout learns to find the answer in the spikes. `AutoCriticalReservoir` builds one from leaky
integrate-and-fire neurons, sets its recurrent weights near a critical value and trains the readout
with ridge regression.

## The critical weight

Freddi, Cicala, Marzetti and Basti derive a critical mean weight from a mean-field equation
([Scientific Reports 15, 34709, 2025](https://doi.org/10.1038/s41598-025-18004-y)). Without a
refractory period it is the threshold divided by the number of connections that a neuron receives.
A neuron of this class adds `leak` times its input to the membrane, so its critical mean weight is

`w_critical = threshold / (leak * n_neurons * connectivity)`

When the membranes are spread evenly between 0 and the threshold, a spike causes one more on
average at this weight. Below it a disturbance dies out. Above it most neurons fire at every step as
soon as the input makes some of them fire, and the spikes say little about the input any more.

The weights are normally distributed with the mean `relative_weight * w_critical` and the standard
deviation `w_critical / 2`. The formula does not know your input. `metrics` measures how near to the
critical state a run comes.

## `AutoCriticalReservoir`

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `n_inputs` | (required) | Input channels |
| `n_neurons` | 1000 | Neurons |
| `n_outputs` | 10 | Values that the readout gives |
| `threshold` | 1.0 | Membrane value from which a neuron fires |
| `leak` | 0.1 | Share of the membrane that is replaced by the input in a step |
| `connectivity` | 0.1 | Probability of a connection |
| `seed` | 42 | Seed of all weights |
| `relative_weight` | 0.9 | Mean recurrent weight as a share of the critical one |

- `step(x)`: advance by one step and return the spikes
- `run(inputs)`: run a sequence of shape (steps, n_inputs) from rest and return the spikes of shape (steps, n_neurons)
- `fit_readout(states, targets, ridge)`: train the readout
- `predict(states)`: apply the readout
- `train_and_predict(train_inputs, train_targets, test_inputs)`: the three calls in one
- `metrics(inputs)`: run a sequence and return `ReservoirMetrics`

`relative_weight=0` gives weights around zero, which is the network of the versions up to 4.3.0.

## `ReservoirMetrics`

| Field | Meaning |
|-------|---------|
| `firing_fraction` | Share of the neurons that fire in a step |
| `branching_ratio` | Spikes of the next step that appear or vanish when the spike of one neuron does |
| `criticality_error` | Distance of the branching ratio from 1 |
| `kernel_quality` | Rank of the states over the number of steps |
| `spectral_radius` | Largest absolute eigenvalue of the recurrent weights |

## Usage

```python
import numpy as np
from sc_neurocore.reservoir import AutoCriticalReservoir

rng = np.random.default_rng(0)
signal = 5 * rng.random((800, 1))
previous = np.roll(signal, 1, axis=0)

reservoir = AutoCriticalReservoir(n_inputs=1, n_neurons=200, n_outputs=1)
print(reservoir.metrics(signal[:300]).summary())

states = reservoir.run(signal)
reservoir.fit_readout(states[20:600], previous[20:600], ridge=1.0)
answer = reservoir.predict(states[600:])
print(f"{np.corrcoef(answer[:, 0], previous[600:, 0])[0, 1]:.2f}")
```

[Tutorial 74](../tutorials/74_reservoir.md) shows what the input, the weights and the size do.

::: sc_neurocore.reservoir
    options:
      show_root_heading: true
