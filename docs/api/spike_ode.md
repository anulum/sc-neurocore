# Spiking Neural ODEs

A layer of spiking neurons whose membrane equation is integrated with adaptive steps.

- `ODELIFDynamics`: the leaky integrate-and-fire membrane, `dv/dt = -(v - v_rest) / tau_mem + I / C_mem`, with its threshold and reset. A subclass can give another derivative.
- `SpikingODELayer`: integrates one interval of constant input after another and counts the spikes.

Every neuron takes its own steps, as long as the estimated error of the voltage stays below `tolerance`. The time at which it reaches the threshold is bracketed to `dt_min` and interpolated inside the bracket. The neuron is then reset and goes on, so an interval can hold any number of spikes, and the result does not depend on the other neurons or on how a time is divided into intervals. An interval that needs more than `max_steps_per_interval` steps raises `RuntimeError` and changes nothing.

The layer works on NumPy arrays and has no gradients.

```python
from sc_neurocore.spike_ode import SpikingODELayer, ODELIFDynamics
```

See [Tutorial 82: Spiking Neural ODEs](../tutorials/82_spike_ode.md) for usage examples.

::: sc_neurocore.spike_ode.ode_layer
