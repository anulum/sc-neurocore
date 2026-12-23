<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 16: Debugging SC Networks

A stochastic computing (SC) network with a mistake still returns plausible numbers, because every
result is noisy anyway. This tutorial shows how to tell noise from error: compare with the exact
product, look at the streams, and follow the values from layer to layer.

The examples build on one another; run them in order.

## 1. Compare with the exact result

A unipolar `VectorizedSCLayer` estimates `weights @ x`. The noise shrinks with the length of the
streams, a mistake does not. Average several layers with different seeds and compare the rest with
the noise that is expected:

```python
import numpy as np
from sc_neurocore import VectorizedSCLayer

weights = np.random.default_rng(0).uniform(size=(8, 50))
x = np.random.default_rng(1).uniform(0.1, 0.9, size=50)

def deviation(layers, exact):
    """Mean error of the outputs in units of its standard error."""
    outputs = np.array([layer.forward(x) for layer in layers])
    standard_error = outputs.std(axis=0, ddof=1) / np.sqrt(len(layers))
    return np.abs((outputs.mean(axis=0) - exact) / standard_error).mean()

layers = [
    VectorizedSCLayer.from_exported_weights({"weight": weights}, length=256, seed=seed)
    for seed in range(100)
]
print(f"right weights: {deviation(layers, weights @ x):.1f} standard errors")
print(f"one row swapped: {deviation(layers, weights[[1, 0, 2, 3, 4, 5, 6, 7]] @ x):.1f}")
```

```text
right weights: 1.1 standard errors
one row swapped: 22.7
```

About one standard error is noise. Many of them are a mistake.

## 2. Streams that are not independent

An AND gate multiplies only independent streams. With the same seed two encoders draw the same
random numbers, and the gate returns the smaller value:

```python
from sc_neurocore import BitstreamEncoder

def product(seed_a, seed_b):
    """Mean of the AND of two streams for 0.7 and 0.3."""
    a = BitstreamEncoder(length=20_000, seed=seed_a).encode(0.7)
    b = BitstreamEncoder(length=20_000, seed=seed_b).encode(0.3)
    return np.mean(a & b)

print(f"same seed: {product(42, 42):.2f}")
print(f"different seeds: {product(42, 137):.2f}")
print(f"exact: {0.7 * 0.3:.2f}")
```

```text
same seed: 0.30
different seeds: 0.21
exact: 0.21
```

## 3. Values outside the range

Unipolar streams represent 0 to 1, and a layer refuses other values. The usual cause is the output
of the layer before: `forward` returns a sum over the inputs, which is mostly larger than 1:

```python
first = VectorizedSCLayer(n_inputs=50, n_neurons=64, length=256, seed=1)
second = VectorizedSCLayer(n_inputs=64, n_neurons=10, length=256, seed=2)
hidden = first.forward(x)
try:
    second.forward(hidden)
except ValueError as error:
    print(f"{error}, got {hidden.min():.1f} to {hidden.max():.1f}")
```

```text
Input probabilities must be in [0, 1], got 10.8 to 16.7
```

## 4. Do not silence the message

Clipping the values makes the message go away and hides the mistake: every input of the second
layer is then 1, whatever the network was shown. Divide by the number of inputs instead:

```python
def share_at_limit(values):
    """Share of the values that are 1 or more."""
    return f"{np.mean(values >= 1.0):.0%} at the limit"

print("clipped:", share_at_limit(np.clip(hidden, 0.0, 1.0)))
print("divided:", share_at_limit(hidden / first.n_inputs))
```

```text
clipped: 100% at the limit
divided: 0% at the limit
```

The divided values lie closer together after every layer, so deep networks need longer streams.
[Tutorial 19](19_sc_theory_deep_dive.md) measures it.

## 5. Look at the weights

Weights that have all moved to one value or to the limits carry no information. Three numbers
show it:

```python
def weight_report(weights):
    """Spread of the weights and the share at the limits."""
    limits = np.mean((weights < 0.05) | (weights > 0.95))
    return f"spread {weights.std():.2f}, {limits:.0%} near a limit"

print("random:", weight_report(first.weights))
print("collapsed:", weight_report(np.full((64, 50), 0.5)))
print("saturated:", weight_report(np.round(first.weights)))
```

```text
random: spread 0.29, 10% near a limit
collapsed: spread 0.00, 0% near a limit
saturated: spread 0.50, 100% near a limit
```

If you change `layer.weights` yourself, the streams of the old weights stay in use. Build a new
layer with `VectorizedSCLayer.from_exported_weights` instead.

## 6. Compare with the Rust engine

The engine draws other random numbers, so single results differ. Compare averages. Its layer
returns the same sums:

```python
from sc_neurocore_engine import DenseLayer

engine = [DenseLayer(50, 8, 256, seed=seed) for seed in range(100)]
for member in engine:
    member.set_weights(weights.tolist())
outputs = np.array([member.forward(x.tolist(), seed=seed + 1) for seed, member in enumerate(engine)])
difference = np.abs(outputs.mean(axis=0) - weights @ x).max()
print("averages within 0.2 of the exact sums:", difference < 0.2)
```

```text
averages within 0.2 of the exact sums: True
```

## 7. Measure the time

Time several calls after a first one, and take the median, because other programs disturb single
measurements:

```python
import time

def milliseconds(length):
    """Median time of one forward pass."""
    layer = VectorizedSCLayer(n_inputs=50, n_neurons=128, length=length, seed=0)
    layer.forward(x)
    times = []
    for _ in range(20):
        start = time.perf_counter()
        layer.forward(x)
        times.append(time.perf_counter() - start)
    return 1000 * np.median(times)

for length in (256, 4096):
    print(f"L={length}: {milliseconds(length):.2f} ms")
```

The figures depend on your computer.

## Further reading

- [Tutorial 05: Rust Engine Performance](05_rust_engine_performance.md)
- [Tutorial 18: Ensembles of SC Networks](18_ensemble_methods.md)
- [API: Layers](../api/layers.md)
