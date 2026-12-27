# Tutorial 82: Spiking Neural ODEs

A clock-driven simulation moves every spike to the next tick of its clock. `SpikingODELayer`
integrates the membrane equation with steps that adapt to the voltage and finds the time of each
spike inside the step.

## A layer

The input is constant during an interval. `forward` takes one row of inputs per interval and gives
the number of spikes of every neuron:

```python
import numpy as np
from sc_neurocore.spike_ode import ODELIFDynamics, SpikingODELayer

dynamics = ODELIFDynamics(
    tau_mem=20.0,     # membrane time constant (ms)
    v_rest=0.0,       # resting potential
    v_threshold=1.0,  # spike threshold
    v_reset=0.0,      # voltage after a spike
)
layer = SpikingODELayer(n_inputs=32, n_neurons=16, dynamics=dynamics)

rng = np.random.default_rng(42)
inputs = 0.5 * rng.standard_normal((100, 32))
counts = layer.forward(inputs, interval=1.0)
print(counts.shape, int(counts.sum()))
```

```text
(100, 16) 114
```

## Compared with the exact solution

With a constant input the leaky neuron spikes at a period that can be written down. Euler steps of
1 ms miss it, the layer does not:

```python
drive, tau, duration = 0.35, 20.0, 1000.0
end = drive * tau
exact = int(duration / (tau * np.log(end / (end - 1.0))))

v, euler = 0.0, 0
for _ in range(1000):
    v += -v / tau + drive
    if v >= 1.0:
        v, euler = 0.0, euler + 1

single = SpikingODELayer(n_inputs=1, n_neurons=1)
single.W = np.array([[drive]])
adaptive = int(single.step(np.ones(1), interval=duration)[0])
print(f"exact {exact}, Euler with 1 ms {euler}, adaptive {adaptive}")
```

```text
exact 324, Euler with 1 ms 250, adaptive 324
```

The weights `W` are an ordinary array with one row per neuron and can be replaced as here.

## Step by step

`step` integrates one interval and keeps the voltages for the next one:

```python
layer.reset()
first_half = sum(layer.step(x, interval=1.0) for x in inputs[:50])
second_half = sum(layer.step(x, interval=1.0) for x in inputs[50:])
print(int(first_half.sum()), int(second_half.sum()))
```

```text
65 49
```

## Another membrane

A subclass gives another derivative. It has to work element by element, since every neuron is
integrated with its own steps:

```python
class Quadratic(ODELIFDynamics):
    """Quadratic integrate-and-fire neuron."""

    def dvdt(self, v, I):
        """Return the change of the voltage per ms."""
        return v * v + I


quadratic = SpikingODELayer(n_inputs=1, n_neurons=1, dynamics=Quadratic(v_threshold=5.0))
quadratic.W = np.array([[0.04]])
print(int(quadratic.step(np.ones(1), interval=100.0)[0]))
```

```text
13
```

## Accuracy and cost

- `tolerance` is the largest estimated error of the voltage in one step, 1e-6 by default.
- `dt_min` is the smallest step and the width to which a crossing is bracketed.
- `max_steps_per_interval` stops an interval that needs more steps, with `RuntimeError`. The rest of
  an interval is never left out.
- The layer evaluates the derivative for all neurons as often as the busiest one needs it. For large
  networks on a fixed clock take an ordinary layer.
- It has no gradients. To train a spiking network see `sc_neurocore.training`.

## References

- Bogacki and Shampine (1989). "A 3(2) pair of Runge-Kutta formulas." Applied Mathematics Letters
  2(4):321-325. The method of the steps and their error estimate.
