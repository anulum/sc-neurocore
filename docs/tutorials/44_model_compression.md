<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 44: Compress a Trained Network

A trained network usually works with fewer weights and with fewer bits for each weight. This
tutorial trains a small classifier for handwritten digits, removes weights and neurons, lowers the
precision, and measures after every step how many digits are still recognised.

The functions of `sc_neurocore.compression` take a list with one weight matrix for each layer, in
the shape `(neurons, inputs)`, and return new matrices. The matrices you pass stay as they are.

Install the packages with `pip install sc-neurocore scikit-learn`. The examples build on one
another; run them in order.

## 1. A network to compress

The network has 64 inputs, 48 hidden neurons and 10 outputs, and is trained in NumPy:

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()
x_train, x_test, y_train, y_test = train_test_split(
    digits.data / 16.0, digits.target, test_size=300, random_state=0, stratify=digits.target
)

def forward(weights, images):
    """Activity of the hidden neurons and the scores of the ten digits."""
    hidden = np.maximum(0.0, images @ weights[0].T)
    return hidden, hidden @ weights[1].T

rng = np.random.default_rng(0)
weights = [rng.normal(0, 0.15, (48, 64)), rng.normal(0, 0.15, (10, 48))]
for _ in range(600):
    hidden, scores = forward(weights, x_train)
    share = np.exp(scores - scores.max(axis=1, keepdims=True))
    error = (share / share.sum(axis=1, keepdims=True) - np.eye(10)[y_train]) / len(x_train)
    back = (error @ weights[1]) * (hidden > 0)
    weights = [weights[0] - 0.5 * back.T @ x_train, weights[1] - 0.5 * error.T @ hidden]

def accuracy(weights):
    """Share of the test images whose highest score is the right digit."""
    scores = forward(weights, x_test)[1].round(9)  # equal scores: the first digit counts
    return np.mean(scores.argmax(axis=1) == y_test)

print(f"{sum(w.size for w in weights)} weights, accuracy {accuracy(weights):.1%}")
```

```text
3552 weights, accuracy 97.3%
```

## 2. Remove small weights

`prune_weights` sets weights to zero. With `method="percentile"` the threshold is the share of the
weights to remove from each layer, in percent; by default it is the largest magnitude to remove.

```python
from sc_neurocore.compression import prune_weights

for percent in (25, 50, 75, 90):
    pruned, report = prune_weights(weights, threshold=percent, method="percentile")
    print(f"{report.sparsity:.0%} zero, {report.remaining_params:4d} left, accuracy {accuracy(pruned):.1%}")
```

```text
25% zero, 2664 left, accuracy 97.0%
50% zero, 1776 left, accuracy 97.3%
75% zero,  888 left, accuracy 90.0%
90% zero,  356 left, accuracy 63.7%
```

The matrices keep their shape. A zero saves something only when the hardware leaves the weight out;
a block RAM that stores the whole matrix stays as large as before.

## 3. Remove neurons that do little

`prune_neurons` makes the matrices smaller: it removes the row of a neuron and the column in the
next layer that reads it. It takes the activity of the neurons, one array for each layer:

```python
from sc_neurocore.compression import prune_neurons

activity = forward(weights, x_train)[0].mean(axis=0)
rates = [activity, np.full(10, np.inf)]
for threshold in (0.1, 0.5, 1.0):
    smaller, report = prune_neurons(weights, firing_rates=rates, activity_threshold=threshold)
    print(f"below {threshold}: {report.pruned_neurons:2d} neurons removed, "
          f"{smaller[0].shape} and {smaller[1].shape}, accuracy {accuracy(smaller):.1%}")
```

```text
below 0.1: 13 neurons removed, (35, 64) and (10, 35), accuracy 97.3%
below 0.5: 19 neurons removed, (29, 64) and (10, 29), accuracy 97.3%
below 1.0: 27 neurons removed, (21, 64) and (10, 21), accuracy 93.7%
```

The outputs of the network are neurons too. The infinite rates keep all ten of them; an output at
or below the threshold would be removed, and the digits after it would move up by one.

Without `firing_rates`, the length of a neuron's weight vector takes the place of the activity.

## 4. Fewer bits for each weight

`quantize_weights` rounds each matrix to the values that a signed number with the given bits can
hold, scaled to the largest weight of the matrix. `bits` goes from 2 to 16; other numbers are set to
the nearer end.

```python
from sc_neurocore.compression import quantize_weights

for bits in (16, 8, 6, 4, 3, 2):
    coarse = quantize_weights(weights, bits=bits)
    print(f"{bits:2d} bits: accuracy {accuracy(coarse):.1%}")
```

```text
16 bits: accuracy 97.3%
 8 bits: accuracy 97.3%
 6 bits: accuracy 97.0%
 4 bits: accuracy 97.3%
 3 bits: accuracy 93.3%
 2 bits: accuracy 32.3%
```

Two bits leave the three values -1, 0 and 1 times the largest weight, and several digits can then
reach the same score. Without the rounding in `accuracy`, the last bit of the arithmetic, which
differs between processors, would pick one of them.

Zeros stay zeros, so pruning and rounding can be combined:

```python
both = quantize_weights(prune_weights(weights, threshold=50, method="percentile")[0], bits=6)
print(f"{np.mean([np.mean(w == 0) for w in both]):.0%} zero, accuracy {accuracy(both):.1%}")
```

```text
50% zero, accuracy 97.0%
```

That holds for the symmetric grid, which is the default. With `symmetric=False` the grid runs from
the smallest to the largest weight and need not contain the zero.

## 5. Weights as bitstreams

In stochastic computing a weight is the probability of a one in a stream. A weight of 0.002 gives
half a one in a stream of 256 bits, and one of 0.998 misses half a one. `prune_stochastic` replaces
both by the nearest constant, 0 or 1, for which the hardware needs no random numbers:

```python
from sc_neurocore.compression import prune_stochastic

streams = [np.array([[0.002, 0.3, 0.998, 1.0]])]
simple, report = prune_stochastic(streams, bitstream_length=256, min_popcount_bits=1.0)
print(simple[0], f"{report.pruned_params} zero, {report.constant_params} constant")
```

```text
[[0.  0.3 1.  1. ]] 1 zero, 2 constant
```

## 6. Delays

Trained delays are fractions of a step; hardware needs whole steps. `quantize_delays` rounds to a
multiple of `resolution`:

```python
from sc_neurocore.compression import quantize_delays

print(quantize_delays(np.array([1.3, 2.7, 4.1, 0.8]), resolution=1))
print(quantize_delays(np.array([1.3, 2.7, 4.1, 0.8]), resolution=2, max_delay=2))
```

```text
[1 3 4 1]
[2 2 2 0]
```

A coarse resolution turns short delays into zero, so check the behaviour of the network afterwards.

## Fit a device

`fit_to_target` in `sc_neurocore.optimizer` tries prunings and precisions one after another and keeps
a step only when synthesis and routing confirm that the design fits. The
[Optimiser API](../api/optimizer.md#deterministic-resource-fitting) has an example. It checks
capacity and timing; the accuracy on your data you measure yourself, as above.

## Further reading

- [SNN Model Compression](../api/compression.md) lists all parameters.
- [Tutorial 07: Classifying Digits with Bitstreams](07_mnist_sc_classification.md)
- S. Han, H. Mao, W. J. Dally: Deep Compression: Compressing Deep Neural Networks with Pruning,
  Trained Quantization and Huffman Coding. ICLR 2016.
