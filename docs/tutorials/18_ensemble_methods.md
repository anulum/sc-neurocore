<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 18: Ensembles of SC Networks

A bitstream of length L estimates a probability with an error of the order of 1/√L. Averaging N
independent estimates divides that error by √N, just as a stream N times as long does. This
tutorial measures the effect for one layer and builds a small ensemble on it.

The examples build on one another; run them in order.

## 1. The noise of one layer

`VectorizedSCLayer.forward` returns for each neuron the sum over the inputs of the products x · w.
For comparison `layer.weights @ x` gives the exact value:

```python
import numpy as np
from sc_neurocore import VectorizedSCLayer

x = np.random.default_rng(0).uniform(0.1, 0.9, size=50)

def layer_noise(length):
    """Standard deviation of the output over 200 runs, mean of ten neurons."""
    layer = VectorizedSCLayer(n_inputs=50, n_neurons=10, length=length, seed=1)
    return np.std([layer.forward(x) for _ in range(200)], axis=0).mean()

noise = {length: layer_noise(length) for length in (64, 256, 1024)}
for length, value in noise.items():
    print(f"L={length}: {value / noise[64]:.2f} of the noise at L=64")
```

```text
L=64: 1.00 of the noise at L=64
L=256: 0.48 of the noise at L=64
L=1024: 0.24 of the noise at L=64
```

A stream four times as long halves the noise.

## 2. Repeat one layer or combine several

Each call of `forward` draws new input streams. The streams of the weights are drawn once, when
the layer is built. Repeating one layer therefore averages out only the noise of the inputs; members
with the same weights and different seeds average out both:

```python
weights = np.random.default_rng(1).uniform(size=(10, 50))

def member(seed, length=256):
    """A layer with the given weights and random streams of its own."""
    return VectorizedSCLayer.from_exported_weights({"weight": weights}, length=length, seed=seed)

def error(outputs):
    """Root mean square distance of the averaged outputs from the exact ones."""
    return np.sqrt(np.mean((np.mean(outputs, axis=0) - weights @ x) ** 2))

one = member(0)
print(f"one run: {error([one.forward(x)]):.2f}")
print(f"one layer, 64 runs: {error([one.forward(x) for _ in range(64)]):.2f}")
print(f"64 layers, one run each: {error([member(seed).forward(x) for seed in range(64)]):.2f}")
```

```text
one run: 0.18
one layer, 64 runs: 0.09
64 layers, one run each: 0.02
```

Repeating a layer costs only time, but its error stops falling where that of the weight streams
begins.

## 3. Average the scores or count the votes

For a classification each member proposes the neuron with the largest output. The members can vote,
or their outputs can be averaged before the decision. Here both are compared with the decision of
the exact products on 300 inputs, with short streams so that the noise matters:

```python
inputs = np.random.default_rng(2).uniform(size=(300, 50))
right = (inputs @ weights.T).argmax(axis=1)
members = [member(seed, length=64) for seed in range(9)]
scores = np.array([[layer.forward(row) for row in inputs] for layer in members])

alone = (scores.argmax(axis=2) == right).mean()
votes = np.array([np.bincount(column).argmax() for column in scores.argmax(axis=2).T])
print(f"one member: {alone:.0%} like the exact decision")
print(f"vote of nine: {(votes == right).mean():.0%}")
print(f"average of nine: {(scores.mean(axis=0).argmax(axis=1) == right).mean():.0%}")
```

```text
one member: 76% like the exact decision
vote of nine: 90%
average of nine: 91%
```

Both correct most of the errors of a single member. A vote needs less wiring in hardware: a class
number per member instead of all scores.

## 4. How sure is the ensemble?

The share of members that agree with the decision tells easy inputs from close ones:

```python
agreement = (scores.argmax(axis=2) == votes).mean(axis=0)
correct = votes == right
for name, chosen in (("all agree", agreement == 1.0), ("others", agreement < 1.0)):
    print(f"{name}: {chosen.sum()} inputs, {correct[chosen].mean():.0%} like the exact decision")
```

```text
all agree: 89 inputs, 100% like the exact decision
others: 211 inputs, 86% like the exact decision
```

## 5. Networks of several layers

The output of a layer is a sum over its inputs, not a probability. Divide it by the number of
inputs before you encode it for the next layer; clipping it to 1 instead would saturate every
hidden neuron:

```python
hidden = one.forward(x)
print(f"sums: {hidden.min():.1f} to {hidden.max():.1f}")
probabilities = hidden / one.n_inputs
print(f"probabilities: {probabilities.min():.2f} to {probabilities.max():.2f}")
```

```text
sums: 11.2 to 13.5
probabilities: 0.22 to 0.27
```

## 6. On an FPGA

Members that run side by side multiply the area and keep the latency; one layer that runs N times
keeps the area and multiplies the time. In both cases each member or run needs seeds of its own for
the weight streams too, for the reason measured in section 2. This tutorial names no resource
figures, because none have been synthesised for these examples.

## Further reading

- [Tutorial 01: Stochastic Computing Fundamentals](01_stochastic_computing_fundamentals.md)
- [Tutorial 19: Stochastic Computing Theory](19_sc_theory_deep_dive.md)
- [API: Layers](../api/layers.md)
