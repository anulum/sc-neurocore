<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 37: JAX JIT Training

SC-NeuroCore supports JAX for JIT-compiled, GPU-accelerated SNN training.
JAX's functional transformation model (grad, jit, vmap) enables efficient
surrogate gradient computation on stochastic computing layers.

## Prerequisites

```bash
pip install "sc-neurocore[jax]"
```

## 1. JAX Dense Layer

The `JaxSCDenseLayer` provides a JAX-compatible SC dense layer. Inputs of
shape `(n_inputs,)` are projected through the layer weights into neuron
currents; direct current vectors of shape `(n_neurons,)` remain supported for
low-level experiments. For a layer with as many inputs as neurons, say which of
the two you pass: `layer.step(x, values="inputs")` or `values="currents"`.

```python
import jax.numpy as jnp
from sc_neurocore.layers.jax_dense_layer import JaxSCDenseLayer

weights = jnp.asarray(
    [
        [1.0, 0.0, 0.2, 0.0],
        [0.0, 0.8, 0.0, 0.2],
        [0.5, 0.5, 0.0, 0.0],
    ],
    dtype=jnp.float32,
)
layer = JaxSCDenseLayer(
    n_inputs=4,
    n_neurons=3,
    bitstream_length=256,
    weights=weights,
    seed=42,
)

# Single input vector: shape (n_inputs,)
spikes = layer.step(jnp.asarray([0.9, 0.1, 0.5, 0.0], dtype=jnp.float32))
print(f"Step spikes: {spikes}")

# Time sequence: shape (T, n_inputs)
spike_train = layer.run(
    jnp.asarray(
        [
            [0.9, 0.1, 0.5, 0.0],
            [0.0, 0.8, 0.0, 0.2],
        ],
        dtype=jnp.float32,
    )
)
print(f"Spike train shape: {spike_train.shape}")
```

```text
Step spikes: [1 0 0]
Spike train shape: (2, 3)
```

Constructor and runtime inputs fail closed: dimensions must be positive,
`weights` must have shape `(n_neurons, n_inputs)`, `seed` must fit the JAX PRNG
range, neuron parameters must be known finite values, and runtime arrays must
be floating-point, finite, non-empty, and shape-compatible.

## 2. Surrogate Gradient Training

SC-NeuroCore exposes two explicit JAX surrogate paths:

- `custom_vjp` — hard spikes forward, fast-sigmoid proxy backward
- `legacy_stop_gradient` — historical straight-through reset path

For new work, prefer `custom_vjp`:

```python
import jax.numpy as jnp
from sc_neurocore.accel.jax_backend import jax_surrogate_gradient_step

weights = [jnp.asarray([[0.4, -0.1], [0.2, 0.5]], dtype=jnp.float32)]
x = jnp.asarray([[1.0, 0.2], [0.3, 1.1]], dtype=jnp.float32)
targets = jnp.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float32)

updated, loss_value = jax_surrogate_gradient_step(
    weights,
    x,
    targets,
    n_steps=5,
    lr=1e-2,
    surrogate_path="custom_vjp",
)
print(f"Loss before the step: {loss_value:.4f}")
```

```text
Loss before the step: 0.6031
```

The legacy route remains available when you need direct comparison:

```python
updated_legacy, loss_legacy = jax_surrogate_gradient_step(
    weights,
    x,
    targets,
    n_steps=5,
    lr=1e-2,
    surrogate_path="legacy_stop_gradient",
)
print(f"Loss before the step: {loss_legacy:.4f}")
```

```text
Loss before the step: 0.6478
```

## 3. Training Loop on Synthetic Data

A network of your own needs only `jax.grad` and `jax.jit`. This one has two
layers of leaky neurons. A sigmoid of the voltage stands for the spike, so the
gradient passes through the threshold and through the reset.

```python
import jax
import jax.numpy as jnp

n_inputs, n_hidden, n_outputs = 10, 32, 3
n_steps = 50
tau = 5.0  # time steps
slope = 4.0  # of the sigmoid at the threshold
lr = 3.0

k1, k2 = jax.random.split(jax.random.PRNGKey(42))
w1 = jax.random.normal(k1, (n_inputs, n_hidden)) * 0.5
w2 = jax.random.normal(k2, (n_hidden, n_outputs)) * 0.5


def neuron_step(v, current):
    """Advance one layer by a step and return its voltage and its spikes."""
    v = v + (current - v) / tau
    spikes = jax.nn.sigmoid(slope * (v - 1.0))
    return v * (1.0 - spikes), spikes


def forward(w1, w2, x_seq):
    """Return the mean output of a sequence of shape (n_steps, n_inputs)."""
    v1, v2 = jnp.zeros(n_hidden), jnp.zeros(n_outputs)
    total = jnp.zeros(n_outputs)
    for x in x_seq:
        v1, hidden = neuron_step(v1, x @ w1)
        v2, output = neuron_step(v2, hidden @ w2)
        total = total + output
    return total / n_steps


def loss_fn(w1, w2, x_seq, target):
    """Return the mean squared distance to the target."""
    return jnp.mean((forward(w1, w2, x_seq) - target) ** 2)


loss_and_gradients = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1)))
target = jnp.array([1.0, 0.0, 0.0])

for epoch in range(101):
    x_seq = jax.random.uniform(jax.random.PRNGKey(epoch), (n_steps, n_inputs))
    loss, (g1, g2) = loss_and_gradients(w1, w2, x_seq, target)
    w1, w2 = w1 - lr * g1, w2 - lr * g2
    if epoch % 25 == 0:
        print(f"Epoch {epoch}: loss = {loss:.3f}")
```

```text
Epoch 0: loss = 0.283
Epoch 25: loss = 0.029
Epoch 50: loss = 0.013
Epoch 75: loss = 0.004
Epoch 100: loss = 0.003
```

The slope decides whether the network learns at all: far below the threshold the
sigmoid is flat.

*Correction, 27 December 2026.* The example had a slope of 10, a `tau` of 20 and
weights a fifth as large. With these numbers the gradients vanish and the loss
stays at 0.333.

## 4. Batches and GPUs

`jax.vmap` turns the function for one sequence into one for a batch:

```python
batched_loss = jax.jit(jax.vmap(loss_fn, in_axes=(None, None, 0, None)))
batch = jax.random.uniform(jax.random.PRNGKey(7), (8, n_steps, n_inputs))
print(batched_loss(w1, w2, batch, target).shape)
```

```text
(8,)
```

The same code runs on a GPU when a JAX with support for it is installed.
`jax.devices()` lists what JAX has found.

## 5. Export Trained Weights to SC

A packed stochastic layer takes weights from -1 to 1. Divide by the largest
one, and multiply its output with it again. The matrix of the layer has a row for
each neuron, the one above a column:

```python
import numpy as np
from sc_neurocore import VectorizedSCLayer

weights = np.asarray(w1).T
largest = np.abs(weights).max()
exported = {"weight": weights / largest, "encoding": "bipolar"}
sc_layer = VectorizedSCLayer.from_exported_weights(exported, length=16384, seed=0)

x = np.full(n_inputs, 0.5)
estimate = sc_layer.forward(x) * largest
exact = weights @ x
print("Exact:   ", np.round(exact[:4], 2))
print("Estimate:", np.round(estimate[:4], 2))
```

```text
Exact:    [ 1.15  0.68  1.39 -0.33]
Estimate: [ 1.08  0.72  1.33 -0.33]
```

The estimate gets closer with the length of the bitstreams; its error falls with
the square root of the length.

*Correction, 27 December 2026.* The example called `set_weights` and `forward` of
`SCDenseLayer`, which has neither, and mapped the weights to 0 to 1, which changes
what the layer computes.

## 6. Holonomic Adapters with JAX

The SCPN holonomic adapters compile their inner step with `jax.jit` where JAX is
installed and use NumPy otherwise. The inner step is differentiable; the bitstreams
that `step_jax` returns are drawn by a comparison and carry no gradient:

```python
from sc_neurocore.adapters.holonomic.l1_quantum import L1_QuantumAdapter

adapter = L1_QuantumAdapter()
print(adapter.step_jax(dt=0.01).shape)
```

```text
(1000, 1024)
```

## JAX vs PyTorch vs NumPy

| Feature | JAX | PyTorch | NumPy |
|---------|-----|---------|-------|
| Autodiff | `jax.grad` (functional) | `loss.backward()` (imperative) | Manual |
| JIT | `jax.jit` (trace-based) | `torch.compile` | N/A |
| GPU | Automatic | `.to("cuda")` | N/A (use CuPy) |
| Batch | `jax.vmap` | `DataLoader` | Manual |
| SC integration | `JaxSCDenseLayer` | `SpikingNet` → `to_sc_weights()` | `VectorizedSCLayer` |
| Best for | Research, custom surrogates | Production training | Inference, co-sim |

## Runnable Demo

```bash
PYTHONPATH=src python examples/jax_training_demo.py
```

## Further Reading

- [Tutorial 03: Surrogate Gradient Training](03_surrogate_gradient_training.md) — PyTorch path
- [Tutorial 20: Adapter Ecosystem](20_adapter_ecosystem.md) — JAX holonomic adapters
- [API: Acceleration](../api/accel.md) — JAX/CuPy/MPI backend API
