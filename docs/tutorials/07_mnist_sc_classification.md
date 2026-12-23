<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 07: Classifying Digits with Bitstreams

This tutorial trains a small classifier in floating point, moves its weights into a stochastic
computing (SC) layer and measures how many digits the layer still recognises for different stream
lengths. It uses the 1797 handwritten digits of 8 x 8 pixels that come with scikit-learn, so
nothing is downloaded.

Install the packages with `pip install sc-neurocore scikit-learn`. The examples build on one
another; run them in order.

## 1. The data

The pixels become numbers between 0 and 1, the range of a unipolar stream:

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()
images = digits.data / 16.0
x_train, x_test, y_train, y_test = train_test_split(
    images, digits.target, test_size=300, random_state=0, stratify=digits.target
)
print(x_train.shape, x_test.shape)
```

```text
(1497, 64) (300, 64)
```

## 2. Train with weights that a stream can hold

The streams represent weights between 0 and 1. A softmax classifier only compares its outputs, so
its weights may be shifted by a common amount per input and scaled together without changing a
decision. The training therefore needs no limits:

```python
def softmax(scores):
    """Probabilities of the classes, one row per image."""
    shifted = np.exp(scores - scores.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)

weights = np.zeros((10, 64))
target = np.eye(10)[y_train]
for _ in range(500):
    error = softmax(x_train @ weights.T) - target
    weights -= 0.5 * (error.T @ x_train / len(x_train) + 1e-3 * weights)

def accuracy(scores):
    """Share of the test images whose largest output is the right digit."""
    return np.mean(scores.argmax(axis=1) == y_test)

print(f"floating point: {accuracy(x_test @ weights.T):.1%}")
```

```text
floating point: 95.7%
```

## 3. Move the weights into the range

Subtracting the smallest weight of each input and dividing by the largest value maps all weights
to 0 to 1:

```python
shifted = weights - weights.min(axis=0)
unipolar = shifted / shifted.max()
print(f"range {unipolar.min():.0f} to {unipolar.max():.0f}")
print("same decisions:", np.array_equal(
    (x_test @ unipolar.T).argmax(axis=1), (x_test @ weights.T).argmax(axis=1)
))
```

```text
range 0 to 1
same decisions: True
```

## 4. Classify with bitstreams

`VectorizedSCLayer` multiplies the streams of pixels and weights with AND gates and counts the
ones. Longer streams give a smaller error:

```python
from sc_neurocore import VectorizedSCLayer

def sc_accuracy(length):
    """Accuracy of the SC layer for one stream length."""
    layer = VectorizedSCLayer.from_exported_weights({"weight": unipolar}, length=length, seed=0)
    return accuracy(np.array([layer.forward(image) for image in x_test]))

for length in (64, 256, 1024, 4096):
    print(f"L={length:4d}: {sc_accuracy(length):.1%}")
```

```text
L=  64: 89.7%
L= 256: 94.3%
L=1024: 94.3%
L=4096: 95.7%
```

## 5. Which digits get confused

The confusion matrix has the right digit in the rows and the answer in the columns. Print the
pairs that are mixed up most often with short streams:

```python
layer = VectorizedSCLayer.from_exported_weights({"weight": unipolar}, length=256, seed=0)
answers = np.array([layer.forward(image).argmax() for image in x_test])
confusion = np.zeros((10, 10), dtype=int)
np.add.at(confusion, (y_test, answers), 1)
np.fill_diagonal(confusion, 0)
for index in np.argsort(-confusion, axis=None, kind="stable")[:3]:
    right, answer = divmod(int(index), 10)
    print(f"{right} read as {answer}: {confusion[right, answer]} times")
```

```text
4 read as 8: 2 times
8 read as 1: 2 times
9 read as 5: 2 times
```

## What limits the accuracy

The difference between the best and the second best output has to be larger than the noise. The
shift of the weights in section 3 adds the same amount to all outputs, which costs range without
helping the decision. Bipolar streams avoid it, and [ensembles](18_ensemble_methods.md) lower the
noise.

## Further reading

- [Tutorial 03: Surrogate Gradient Training](03_surrogate_gradient_training.md) trains a network of
  spiking neurons.
- [Tutorial 14: Exporting a Network](14_network_export_deployment.md)
- [Tutorial 19: Stochastic Computing Theory](19_sc_theory_deep_dive.md)
