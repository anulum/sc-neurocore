# Neuromorphic Control

PID control, state estimation and linear-quadratic regulation.

- `SpikingPID`: PID controller. `step` returns the output as a number; `step_spike` returns the size of the P, I and D
  parts as spikes of three neuron populations, without their signs.
- `SpikingKalmanFilter`: linear Kalman filter, a prediction and an update in every step. It computes with ordinary
  numbers.
- `SpikingLQR`: linear-quadratic regulator, `u = -K @ x`, with the gain from the discrete Riccati equation. It computes
  with ordinary numbers and refuses a system that it cannot make stable.

```python
from sc_neurocore.control import SpikingPID, SpikingKalmanFilter, SpikingLQR
```

See [Tutorial 79: Neuromorphic Control](../tutorials/79_control.md) for usage examples.

::: sc_neurocore.control.controllers
    options:
      show_root_heading: true
      members:
        - SpikingPID
        - SpikingKalmanFilter
        - SpikingLQR
