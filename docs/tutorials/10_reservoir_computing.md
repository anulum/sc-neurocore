<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Reservoir Computing with SC Recurrent Layers

Build an Echo State Network (ESN) from a recurrent layer with fixed
weights. The reservoir transforms temporal input into a high-dimensional
spike-rate space; a simple linear readout learns the task.

**Prerequisites**: `pip install sc-neurocore scikit-learn matplotlib`

## 1. Why reservoir computing?

Training recurrent SNNs end-to-end is hard — vanishing/exploding
gradients through the spike nonlinearity. Reservoir computing sidesteps
this: the recurrent layer (reservoir) is **fixed** (random weights),
only the readout is trained. This is biologically plausible and maps
naturally to hardware.

*Correction, 26 December 2026.* `SCRecurrentLayer` computes with
floating-point rates. It draws no bitstreams, so it adds no noise, and
`length` does not change its state. This page said the opposite before.
With `sampled=True` the layer draws the bitstreams of its inputs and its
state, and their noise falls with `length`. In
releases up to 4.3.0 the layer also ignored `spectral_radius` and
`feedback_strength`: every neuron of this example stood at the upper limit,
and the prediction of section 5 was no better than the mean of the series
(NMSE 1.00).

## 2. Build the reservoir

```python
import numpy as np
from sc_neurocore import SCRecurrentLayer, VectorizedSCLayer

np.random.seed(42)
N_RES = 200          # reservoir neurons
N_IN = 3             # input channels
L = 256              # bitstream length
SPECTRAL_RADIUS = 0.9
GAIN = 0.5           # feedback_strength

reservoir = SCRecurrentLayer(
    n_inputs=N_IN,
    n_neurons=N_RES,
    length=L,
    spectral_radius=SPECTRAL_RADIUS,
    feedback_strength=GAIN,
    seed=1,
)

print(f"Reservoir: {N_IN} → {N_RES} neurons, L={L}")
print(f"Spectral radius: {SPECTRAL_RADIUS}")
```

The product of gain and spectral radius controls the reservoir's memory:
the closer it is to 1, the longer the state remembers. All weights are
positive and the state is limited to [0, 1], so a product near 1 also
pushes neurons to the upper limit, where they carry no information.

## 3. Generate a Mackey-Glass time series

The Mackey-Glass equation is a standard benchmark for chaotic
time-series prediction (Mackey & Glass, 1977):

```python
def mackey_glass(n_steps, tau=17, beta=0.2, gamma=0.1, n=10, dt=1.0):
    """Generate Mackey-Glass chaotic time series."""
    history = np.ones(tau + 1) * 1.2
    series = np.zeros(n_steps)
    for t in range(n_steps):
        x_t = history[-1]
        x_tau = history[-tau - 1] if len(history) > tau else history[0]
        dx = beta * x_tau / (1 + x_tau**n) - gamma * x_t
        x_new = x_t + dt * dx
        history = np.append(history, x_new)
        series[t] = x_new
    return series

mg = mackey_glass(5000)
mg = (mg - mg.min()) / (mg.max() - mg.min())  # normalise to [0, 1]
print(f"Mackey-Glass: {len(mg)} steps, range [{mg.min():.2f}, {mg.max():.2f}]")
```

## 4. Drive the reservoir

Feed the time series into the reservoir and collect output states.
We use delay-embedded inputs (current, t-6, t-12) to give the
reservoir a richer input signal:

```python
WASHOUT = 200  # discard transient
TRAIN_LEN = 3000
TEST_LEN = 1000
DELAYS = [0, 6, 12]

def embed_input(series, t, delays):
    return np.array([series[max(0, t - d)] for d in delays])

states = np.zeros((len(mg), N_RES))
for t in range(len(mg)):
    x = embed_input(mg, t, DELAYS)
    x = np.clip(x, 0.01, 0.99)
    states[t] = reservoir.step(x)

# Split into train/test (after washout)
X_train = states[WASHOUT:WASHOUT + TRAIN_LEN]
y_train = mg[WASHOUT + 1:WASHOUT + TRAIN_LEN + 1]  # 1-step ahead target
X_test = states[WASHOUT + TRAIN_LEN:WASHOUT + TRAIN_LEN + TEST_LEN]
y_test = mg[WASHOUT + TRAIN_LEN + 1:WASHOUT + TRAIN_LEN + TEST_LEN + 1]

print(f"Train: {X_train.shape}, Test: {X_test.shape}")
```

## 5. Train the readout

Ridge regression — the only trained component:

```python
from sklearn.linear_model import Ridge

readout = Ridge(alpha=1e-4)
readout.fit(X_train, y_train)

train_pred = readout.predict(X_train)
test_pred = readout.predict(X_test)

train_nmse = np.mean((train_pred - y_train) ** 2) / np.var(y_train)
test_nmse = np.mean((test_pred - y_test) ** 2) / np.var(y_test)

print(f"Train NMSE: {train_nmse:.4f}")
print(f"Test  NMSE: {test_nmse:.4f}")
```

Expected: NMSE of about 0.001 for 1-step ahead prediction with N=200.

## 6. Plot predictions

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

axes[0].plot(y_test[:300], label="True", linewidth=0.8)
axes[0].plot(test_pred[:300], label="Predicted", linewidth=0.8, linestyle="--")
axes[0].set_ylabel("Mackey-Glass value")
axes[0].legend()
axes[0].set_title("SC Reservoir: 1-Step Ahead Prediction")

axes[1].plot(np.abs(y_test[:300] - test_pred[:300]), color="tab:red", linewidth=0.5)
axes[1].set_ylabel("Absolute error")
axes[1].set_xlabel("Time step")

plt.tight_layout()
plt.savefig("reservoir_prediction.png", dpi=150)
```

## 7. Reservoir hyperparameter sweep

The two parameters that set the memory of the reservoir:

```python
results = []
for sr in [0.5, 0.7, 0.9, 0.95, 0.99]:
    for gain in [0.25, 0.5, 1.0]:
        res = SCRecurrentLayer(n_inputs=N_IN, n_neurons=N_RES, seed=1,
                               spectral_radius=sr, feedback_strength=gain)
        s = np.zeros((len(mg), N_RES))
        for t in range(len(mg)):
            x = np.clip(embed_input(mg, t, DELAYS), 0.01, 0.99)
            s[t] = res.step(x)

        Xtr = s[WASHOUT:WASHOUT + TRAIN_LEN]
        ytr = mg[WASHOUT + 1:WASHOUT + TRAIN_LEN + 1]
        Xte = s[WASHOUT + TRAIN_LEN:WASHOUT + TRAIN_LEN + TEST_LEN]
        yte = mg[WASHOUT + TRAIN_LEN + 1:WASHOUT + TRAIN_LEN + TEST_LEN + 1]

        rd = Ridge(alpha=1e-4).fit(Xtr, ytr)
        nmse = np.mean((rd.predict(Xte) - yte) ** 2) / np.var(yte)
        full = np.mean(s[WASHOUT:] >= 1.0)
        results.append((sr, gain, nmse))
        print(f"SR={sr:.2f}  gain={gain:.2f}  NMSE={nmse:.4f}  at the limit: {full:.0%}")
```

## 8. Memory capacity measurement

Quantify how many past time steps the reservoir can recall. The definition
asks for an input without any pattern of its own; the Mackey-Glass series
would let the readout guess the past from the present:

```python
def memory_capacity(states_matrix, input_series, max_delay=50):
    """Sum of R² for delayed reconstructions (Jaeger, 2001)."""
    mc = 0.0
    n = len(states_matrix)
    for d in range(1, max_delay + 1):
        X = states_matrix[d:]
        y = input_series[:n - d]
        rd = Ridge(alpha=1e-4).fit(X, y)
        r2 = rd.score(X, y)
        mc += max(0, r2)
    return mc

noise = np.random.default_rng(1).random(WASHOUT + TRAIN_LEN)
memory = SCRecurrentLayer(n_inputs=1, n_neurons=N_RES, seed=1,
                          spectral_radius=SPECTRAL_RADIUS, feedback_strength=GAIN)
recalled = np.array([memory.step(np.array([value])) for value in noise])
mc = memory_capacity(recalled[WASHOUT:], noise[WASHOUT:])
print(f"Memory capacity: {mc:.1f} (theoretical max: {N_RES})")
```

## 9. Adding STDP to the reservoir

Standard ESNs use fixed weights. Adding STDP to the reservoir
connections enables online adaptation — the reservoir topology
self-organises to match the input statistics:

```python
from sc_neurocore import StochasticSTDPSynapse

# This is a sketch — full implementation uses SCLearningLayer
# which wraps STDP synapses into the recurrent connectivity.
# The key insight: STDP on reservoir connections improves
# memory capacity for non-stationary inputs.
```

## What you learned

- Reservoirs combine fixed recurrent weights with a trained linear readout
- Gain times spectral radius controls memory length; near 1 the state saturates
- Delay embedding enriches the input signal
- NMSE of about 0.001 on Mackey-Glass with 200 neurons
- Memory capacity quantifies the reservoir's temporal information storage
- STDP can adapt reservoir topology online

## Next steps

- Multi-step ahead prediction with iterated readout
- Classification tasks (spoken digit recognition, gesture classification)
- Compare SC reservoir against Brian2 / NEST equivalent
- Deploy reservoir on FPGA with fixed-point weights
