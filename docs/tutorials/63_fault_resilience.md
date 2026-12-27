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
from sc_neurocore.resilience import FaultResilienceSuite, FaultType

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

The weights that fail are drawn by chance, and one draw can be lucky. `seeds` repeats every experiment, the curve gives
the mean, and `results` holds each of them:

```python
report = suite.sweep(FaultType.STUCK_AT_ZERO, rates=[0.5], seeds=range(20))
lost = [result.degradation for result in report.results]
print(f"half of the weights at 0: {np.mean(lost):.0%} lost on average, {max(lost):.0%} at worst")
```

```text
half of the weights at 0: 53% lost on average, 73% at worst
```

## 3. The kinds of damage

| `FaultType` | What happens to a damaged weight |
|-------------|----------------------------------|
| `STUCK_AT_ZERO`, `DEAD_SYNAPSE` | it becomes 0; for the weights a dead cell and a dead connection are the same |
| `STUCK_AT_ONE` | it becomes the largest number that the memory can hold |
| `WEIGHT_BIT_FLIP` | one bit of the stored number changes, each with the same chance, the sign included |
| `NOISY_MEMBRANE` | it gets Gaussian noise |
| `BITSTREAM_BIAS` | it moves towards 0.5 |

The memory is described by `bits`, 8 unless you change it, and `largest`, by default the largest absolute weight of each
matrix. The upper bits do the harm. A wider number has more bits below them, so a single flip hits a harmful one less
often:

```python
for bits in (4, 8, 16):
    stored = FaultResilienceSuite(accuracy, [hidden, readout], bits=bits)
    report = stored.sweep(FaultType.WEIGHT_BIT_FLIP, rates=[0.2], seeds=range(10))
    print(f"{bits:2} bits: {report.degradation_curve(FaultType.WEIGHT_BIT_FLIP)[0][1]:.1%} lost")
```

```text
 4 bits: 48.3% lost
 8 bits: 21.7% lost
16 bits: 6.0% lost
```

The last two kinds have a size, the `strength` of a `FaultModel`: the noise in standard deviations of the matrix, and
the part of the way to 0.5. Without it the rate is the size as well, so noise at a rate of 10 % is weak:

```python
from sc_neurocore.resilience import FaultModel

for strength in (None, 1.0, 3.0):
    fault = FaultModel(FaultType.NOISY_MEMBRANE, rate=0.5, strength=strength)
    print(f"strength {strength}: {suite.run_single(fault).degradation:.1%} lost")
```

```text
strength None: 0.0% lost
strength 1.0: 18.0% lost
strength 3.0: 68.5% lost
```

`BITSTREAM_BIAS` stands for bitstreams that a fault makes more like a fair coin. It has a meaning only
for weights that are probabilities between 0 and 1; give such a suite `largest=1.0`. All six act on the weights,
`NOISY_MEMBRANE` too: a fault in the membrane or in the logic of a neuron needs a test of its own.

## 4. All kinds, layer by layer

`full_audit` applies every kind to one layer at a time, at 1, 5, 10 and 20 %. It takes `seeds` as well:

```python
full = suite.full_audit()
print(full.summary())
```

```text
Fault Resilience Report: 48 experiments
  stuck_at_0: mean_deg=0.006, max_deg=0.030
  stuck_at_1: mean_deg=0.284, max_deg=0.875
  weight_bit_flip: mean_deg=0.035, max_deg=0.130
  dead_synapse: mean_deg=0.006, max_deg=0.030
  noisy_membrane: mean_deg=0.000, max_deg=0.000
  bitstream_bias: mean_deg=0.009, max_deg=0.070
  Most vulnerable layer: 0
```

The mean over all rates hides much. `DEAD_SYNAPSE` repeats the numbers of `STUCK_AT_ZERO`, because the same weights
become 0. Each experiment is in `full.results`:

```python
for result in full.results:
    if result.fault_rate == 0.2:
        print(f"layer {result.layer_index}, {result.fault_type.value:16}{result.degradation:6.1%} lost")
```

```text
layer 0, stuck_at_0        1.5% lost
layer 1, stuck_at_0        0.0% lost
layer 0, stuck_at_1       87.5% lost
layer 1, stuck_at_1       15.0% lost
layer 0, weight_bit_flip  12.5% lost
layer 1, weight_bit_flip   2.0% lost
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
