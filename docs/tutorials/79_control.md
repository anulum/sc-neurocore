# Tutorial 79: Neuromorphic Control

A PID controller that can give its output as spikes, a Kalman filter and a
linear-quadratic regulator. Only the PID controller has a spike output; the
other two compute with ordinary numbers.

This tutorial shows the software. It makes no statement about latency, power
or suitability for a device; those need measurements on that device and in
its control loop.

## Spiking PID Controller

PID control with a separate neuron population for each of the P, I and D
parts:

```python
import numpy as np
from sc_neurocore.control import SpikingPID

pid = SpikingPID(
    Kp=1.0,         # proportional gain
    Ki=0.1,         # integral gain
    Kd=0.01,        # derivative gain
    n_neurons=10,   # neurons per part (30 in all)
    dt=0.01,        # timestep (10 ms)
)

# Setpoint tracking simulation
setpoint = 1.0
measurement = 0.0
trajectory = []

for step in range(400):
    error = setpoint - measurement
    control = pid.step(error)
    measurement += control * 0.01  # simple plant: integrator
    trajectory.append(measurement)

print(f"Final value: {trajectory[-1]:.4f}")
settled = next(i for i, v in enumerate(trajectory) if abs(v - 1.0) < 0.05)
print(f"Within 5 % of the setpoint after {(settled + 1) * 10} ms")

# The same controller, one step further, with spikes as output
rng = np.random.RandomState(42)
spike_output = pid.step_spike(error=0.5, rng=rng)
print(f"Spike output shape: {spike_output.shape}")  # (30,) = [P(10), I(10), D(10)]
print(f"P population: {spike_output[:10].mean():.2f}")
print(f"I population: {spike_output[10:20].mean():.2f}")
print(f"D population: {spike_output[20:30].mean():.2f}")
```

### Population Coding

All neurons of a population fire with the same probability in a step. It is a
tenth of the absolute value of that part of the output, and at most one:

```text
Part of the output   0.0  → no neuron fires
Part of the output   5.0  → each neuron fires with probability 0.5
Part of the output -10.0  → every neuron fires
```

The spikes carry the size of a part and not its sign. Scale the gains so that
the parts stay below ten where their size matters. The derivative part jumps
with the first error, as in `step`, because the controller starts from an
error of zero.

## Spiking Kalman Filter

State estimation from noisy measurements, a prediction and an update in
every step:

```python
from sc_neurocore.control import SpikingKalmanFilter

# 2D tracking: state = [x, y, vx, vy], measurement = [x, y]
A = np.array([[1, 0, 0.1, 0],    # x += vx * dt
              [0, 1, 0, 0.1],    # y += vy * dt
              [0, 0, 1, 0],      # vx constant
              [0, 0, 0, 1]])     # vy constant

H = np.array([[1, 0, 0, 0],      # observe x
              [0, 1, 0, 0]])     # observe y

kf = SpikingKalmanFilter(
    n_states=4,
    n_measurements=2,
    A=A, H=H,
)

# Track a moving target with noisy measurements
rng = np.random.RandomState(7)
true_x, true_y = 0.0, 0.0
vx, vy = 0.1, 0.05
estimates = []

for t in range(100):
    true_x += vx
    true_y += vy
    # Noisy measurement
    z = np.array([true_x + rng.randn() * 0.1,
                  true_y + rng.randn() * 0.1])
    state = kf.step(z)
    estimates.append(state[:2].copy())

error = np.sqrt((estimates[-1][0] - true_x)**2 + (estimates[-1][1] - true_y)**2)
print(f"Final tracking error: {error:.4f}")
```

## Spiking LQR (Linear Quadratic Regulator)

Optimal control for linear systems with quadratic cost:

```python
from sc_neurocore.control import SpikingLQR

# A rotating mass: state = [angle, angular_velocity]
A = np.array([[1.0, 0.1],   # angle += omega * dt
              [0.0, 1.0]])  # omega += torque * dt
B = np.array([[0.0],
              [0.1]])       # torque input

lqr = SpikingLQR(A=A, B=B)

# Stabilise from initial displacement
x = np.array([0.5, 0.0])  # 0.5 rad initial angle
trajectory = [x.copy()]

for t in range(200):
    u = lqr.control(x)
    x = A @ x + B @ u
    trajectory.append(x.copy())

print(f"Initial angle: {trajectory[0][0]:.3f} rad")
print(f"Final angle:   {trajectory[-1][0]:.6f} rad")
print(f"Converged: {abs(trajectory[-1][0]) < 0.001}")
```

The gain is computed once, when the regulator is made, from the solution of
the discrete Riccati equation. A system that no gain of the regulator makes
stable is refused with a `ValueError`, for example a mass without the torque
input. So is a cost `R` that rewards an input: such a cost has no least value,
and no gain is the best one.

## Hardware

The package generates no hardware description for these three classes.
`lqr.gain_matrix` returns the gain as an array that you can use as the weight
matrix of a layer; the [deployment tutorial](14_network_export_deployment.md)
shows how weights leave the package.

## References

- DeWolf et al. (2016). "A spiking neural model of adaptive arm
  control." Proc. R. Soc. B 283:20162134.
- Eliasmith & Anderson (2003). "Neural Engineering: Computation,
  Representation, and Dynamics in Neurobiological Systems." MIT Press.
- Stagsted et al. (2020). "Towards neuromorphic control: A spiking
  neural network based PID controller for UAV." RSS 2020.
