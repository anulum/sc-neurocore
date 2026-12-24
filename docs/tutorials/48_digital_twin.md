<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 48: Test a Network Against Imperfect Hardware

Weights on a chip are never exactly the ones you trained. `FPGAMismatchModel` changes weights and
thresholds the way hardware does, so you can measure how much a network bears before it is built.
This tutorial does that for a small network and then trains one that bears more.

Which imperfection you meet depends on the hardware:

- **Digital circuits, FPGAs included, only round.** A weight of 8 fraction bits is a multiple of
  1/256, and it is the same in every copy of the design. Differences between chips change how fast a
  circuit may run, not what it computes.
- **Analogue and mixed-signal circuits vary.** Every neuron and synapse differs a little from its
  neighbour. A simulation framework for such chips
  ([arXiv:2409.14918](https://arxiv.org/abs/2409.14918)) puts the coefficient of variation of their
  parameters at 10 to 20 %.

Install the packages with `pip install sc-neurocore scikit-learn`. The examples build on one
another; run them in order.

## 1. A network to test

A network with 48 hidden neurons sorts handwritten digits of 8 x 8 pixels into ten classes. The
training may compute with weights that differ from the ones it stores; section 4 uses that:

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

def train(disturb=lambda weights: weights):
    """Train the network; every step computes with the disturbed weights."""
    rng = np.random.default_rng(0)
    weights = [rng.normal(0, 0.15, (48, 64)), rng.normal(0, 0.15, (10, 48))]
    for _ in range(600):
        used = disturb(weights)
        hidden, scores = forward(used, x_train)
        share = np.exp(scores - scores.max(axis=1, keepdims=True))
        error = (share / share.sum(axis=1, keepdims=True) - np.eye(10)[y_train]) / len(x_train)
        back = (error @ used[1]) * (hidden > 0)
        weights = [weights[0] - 0.5 * back.T @ x_train, weights[1] - 0.5 * error.T @ hidden]
    return weights

def accuracy(weights):
    """Share of the test images whose highest score is the right digit."""
    return np.mean(forward(weights, x_test)[1].argmax(axis=1) == y_test)

exact = train()
print(f"accuracy {accuracy(exact):.1%}, largest weight {max(np.abs(w).max() for w in exact):.1f}")
```

```text
accuracy 97.3%, largest weight 1.6
```

## 2. Rounding

`quantize` rounds to a signed fixed-point number whose lower half are fraction bits: 16 bits are Q8.8
with steps of 1/256, 4 bits are Q2.2 with steps of 1/4.

```python
from sc_neurocore.digital_twin import FPGAMismatchModel

print(FPGAMismatchModel(quantization_bits=16).quantize(np.array([0.123, 0.5, -0.333])))
for bits in (16, 8, 4):
    model = FPGAMismatchModel(quantization_bits=bits)
    print(f"{bits:2d} bits: {accuracy([model.quantize(w) for w in exact]):.1%}")
```

```text
[ 0.12109375  0.5        -0.33203125]
16 bits: 97.3%
 8 bits: 97.0%
 4 bits: 94.3%
```

A value outside the range becomes the largest or smallest number of the format. For Q8.8 that is
127.996 and -128:

```python
print(FPGAMismatchModel().quantize(np.array([200.0, -200.0])))
```

```text
[ 127.99609375 -128.        ]
```

## 3. Variation

`apply_to_network_weights` multiplies every weight by its own random factor around 1 and rounds it.
`weight_cv` is the standard deviation of the factor. One draw is one chip, so test many:

```python
def chips(weights, weight_cv, number=50):
    """Accuracy of several chips with the same weights."""
    model = FPGAMismatchModel(weight_cv=weight_cv, seed=0)
    return np.array([accuracy(model.apply_to_network_weights(weights)) for _ in range(number)])

for weight_cv in (0.0, 0.1, 0.2, 0.4):
    results = chips(exact, weight_cv)
    print(f"variation {weight_cv:3.0%}: mean {results.mean():.1%}, worst {results.min():.1%}")
```

```text
variation  0%: mean 97.3%, worst 97.3%
variation 10%: mean 96.8%, worst 94.7%
variation 20%: mean 94.5%, worst 88.0%
variation 40%: mean 83.0%, worst 61.3%
```

The worst chip matters when every chip has to work. A model with the same `seed` draws the same
chips again.

## 4. Train with the variation

If each training step computes with another set of disturbed weights, the training prefers weights
that still work when they change. The update goes to the undisturbed weights:

```python
model = FPGAMismatchModel(weight_cv=0.4, seed=1)
hardened = train(disturb=model.apply_to_network_weights)
for weight_cv in (0.0, 0.1, 0.2, 0.4):
    results = chips(hardened, weight_cv)
    print(f"variation {weight_cv:3.0%}: mean {results.mean():.1%}, worst {results.min():.1%}")
```

```text
variation  0%: mean 96.7%, worst 96.7%
variation 10%: mean 96.1%, worst 95.0%
variation 20%: mean 95.5%, worst 93.0%
variation 40%: mean 91.9%, worst 86.7%
```

Compare the lines with the ones of section 3. The network gives up a little accuracy on perfect
hardware and keeps much more on varying hardware, above all on the worst chip. That is no law: a
network without a hidden layer gained nothing in the same test. Measure it for yours.

## 5. Thresholds and time steps

`perturb_thresholds` does the same for the thresholds of neurons, with `threshold_cv`.
`jitter_timing` returns the length of each time step relative to the ideal one:

```python
model = FPGAMismatchModel(threshold_cv=0.05, clock_jitter_pct=0.01, seed=0)
print(model.perturb_thresholds(np.ones(5)))
print(model.jitter_timing(5).round(3))
```

```text
[1.08984375 1.01953125 1.05078125 1.11328125 1.09375   ]
[0.99  1.01  0.998 0.999 1.004]
```

`mismatch_report` summarises the difference for a list of weight matrices. It draws a new chip:

```python
report = FPGAMismatchModel(weight_cv=0.02).mismatch_report(exact)
print(f"mean {report['mean_absolute_error']:.4f}, largest {report['max_absolute_error']:.4f}")
```

```text
mean 0.0034, largest 0.0656
```

## Further reading

- [Digital Twin](../api/digital_twin.md) lists the parameters.
- [Tutorial 13: Fixed-Point Design](13_fixed_point_design.md)
- [Tutorial 77: Quantisation-Aware Training](77_qat.md) trains with the rounding.
- E. Neftci, G. Indiveri: A device mismatch compensation method for VLSI spiking neural networks.
  IEEE Biomedical Circuits and Systems Conference, 262-265, 2010.
