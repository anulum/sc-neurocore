<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 63: How Much Damage Does a Network Survive?

This tutorial measures how the accuracy of a network falls when the weights that a chip stores are damaged, as
by radiation, wear or defects of production. The `FaultResilienceSuite` damages copies of your weight matrices,
asks your own test for the accuracy and shows how it falls with the share of damaged weights. It works on the
matrices alone, so it needs no hardware and fits every network that you can test as a function of its weights.

The examples build on one another; run them in order.

## 1. A network to damage

Any function will do that takes the list of weight matrices and returns the accuracy between 0 and 1.
Here a layer of 40 leaky neurons with random weights turns noisy pictures of eight patterns into
spike counts, and a second layer compares the counts with the mean of each class:

```python
import numpy as np

rng = np.random.default_rng(42)
patterns = rng.random((8, 64)) < 0.3
labels = np.arange(400) % 8
pictures = 0.6 * patterns[labels] + 0.4 * rng.random((400, 64))


def spike_counts(weights, inputs, steps=30):
    """Spikes of leaky neurons that get the same input in every step."""
    potential = np.zeros((len(inputs), len(weights)))
    counts = np.zeros_like(potential)
    for _ in range(steps):
        potential = 0.9 * potential + inputs @ weights.T
        fired = potential >= 1.0
        counts += fired
        potential[fired] = 0.0
    return counts


hidden = 0.2 * rng.standard_normal((40, 64))
counts = spike_counts(hidden, pictures[:200])
centre = counts.mean(axis=0)
readout = np.stack([counts[labels[:200] == label].mean(axis=0) for label in range(8)]) - centre
readout /= np.linalg.norm(readout, axis=1, keepdims=True)


def accuracy(weights):
    scores = (spike_counts(weights[0], pictures[200:]) - centre) @ weights[1].T
    return float(np.mean(scores.argmax(axis=1) == labels[200:]))


print(f"accuracy without damage: {accuracy([hidden, readout]):.0%}")
```

```text
accuracy without damage: 100%
```

## 2. More and more weights at zero

```python
from sc_neurocore.resilience import FaultResilienceSuite
from sc_neurocore.resilience.fault_suite import FaultType

suite = FaultResilienceSuite(eval_fn=accuracy, weights=[hidden, readout])
report = suite.sweep(FaultType.STUCK_AT_ZERO, rates=[0.1, 0.3, 0.5, 0.7, 0.9])
for rate, lost in report.degradation_curve(FaultType.STUCK_AT_ZERO):
    print(f"{rate:.0%} of the weights are 0: {lost:5.1%} of the accuracy lost")
```

```text
10% of the weights are 0:  3.5% of the accuracy lost
30% of the weights are 0: 10.5% of the accuracy lost
50% of the weights are 0: 34.5% of the accuracy lost
70% of the weights are 0: 65.5% of the accuracy lost
90% of the weights are 0: 98.0% of the accuracy lost
```

The weights that fail are drawn with the `seed` of the experiment, and `sweep` uses 42 for all. One draw
can be lucky. Repeat an important point with several seeds and look at the spread:

```python
from sc_neurocore.resilience import FaultModel

lost = [
    suite.run_single(FaultModel(FaultType.STUCK_AT_ZERO, rate=0.5, seed=seed)).degradation
    for seed in range(20)
]
print(f"half of the weights at 0: {np.mean(lost):.0%} lost on average, {max(lost):.0%} at worst")
```

```text
half of the weights at 0: 53% lost on average, 73% at worst
```

## 3. The kinds of damage

| `FaultType` | What happens to a damaged weight |
|-------------|----------------------------------|
| `STUCK_AT_ZERO`, `DEAD_SYNAPSE` | it becomes 0; the two names do the same |
| `STUCK_AT_ONE` | it becomes 1.0, whatever the size of the other weights |
| `WEIGHT_BIT_FLIP` | it changes its sign; no other bit is flipped |
| `NOISY_MEMBRANE` | it gets Gaussian noise of `rate` times the spread of the matrix |
| `BITSTREAM_BIAS` | it moves the part `rate` of the way to 0.5 |

`BITSTREAM_BIAS` stands for bitstreams that a fault makes more like a fair coin. It has a meaning only
for weights that are probabilities between 0 and 1. All six act on the weights: a fault in the
membrane or in the logic of a neuron needs a test of its own.

## 4. All kinds, layer by layer

`full_audit` applies every kind to one layer at a time, at 1, 5, 10 and 20 %:

```python
full = suite.full_audit()
print(full.summary())
```

```text
Fault Resilience Report: 48 experiments
  stuck_at_0: mean_deg=0.006, max_deg=0.030
  stuck_at_1: mean_deg=0.388, max_deg=0.875
  weight_bit_flip: mean_deg=0.112, max_deg=0.455
  dead_synapse: mean_deg=0.006, max_deg=0.030
  noisy_membrane: mean_deg=0.000, max_deg=0.000
  bitstream_bias: mean_deg=0.009, max_deg=0.070
  Most vulnerable layer: 0
```

The mean over all rates hides much. Each experiment is in `full.results`:

```python
for result in full.results:
    if result.fault_rate == 0.2:
        print(f"layer {result.layer_index}, {result.fault_type.value:16}{result.degradation:6.1%} lost")
```

```text
layer 0, stuck_at_0        1.5% lost
layer 1, stuck_at_0        0.0% lost
layer 0, stuck_at_1       87.5% lost
layer 1, stuck_at_1       37.5% lost
layer 0, weight_bit_flip  45.5% lost
layer 1, weight_bit_flip  17.5% lost
layer 0, dead_synapse      1.5% lost
layer 1, dead_synapse      0.0% lost
layer 0, noisy_membrane    0.0% lost
layer 1, noisy_membrane    0.0% lost
layer 0, bitstream_bias    7.0% lost
layer 1, bitstream_bias    0.0% lost
```

## 5. What to do about it

- Limit the size of a weight. A weight that sticks at the largest value harms a network more than one
  that disappears, so keep the range that the memory can hold close to the range you use.
- Protect the layer that loses most first, for instance with an error-correcting code in its memory.
- Train with the faults you expect: damage the weights in each step of the training with
  `suite.inject_fault` or a function of your own.

Measure again after each change; none of them helps every network.

## Further reading

- [Resilience](../api/resilience.md) lists the classes.
- [Tutorial 27: Fault Tolerance](27_fault_tolerance.md) damages bitstreams instead of weights.
- [Tutorial 48: Digital Twin](48_digital_twin.md) varies the weights as a production process does.
- C. D. Schuman et al.: Resilience and robustness of spiking neural networks for neuromorphic systems. IJCNN 2020.
