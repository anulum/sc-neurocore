<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 75: Normalise the Input of Spiking Neurons

Batch normalisation gives the inputs of a layer a mean of 0 and a spread of 1. Spiking networks need more
care: what matters is how large an input is compared with the threshold, and the inputs change from step to
step. `sc_neurocore.spike_norm` holds five variants from the literature, written in NumPy.

They compute values and no gradients. Their scale `gamma` and shift `beta` start at 1 and 0 and stay there until
you set them. Use them to see what a variant does and to work out thresholds for a circuit. For training, write
the variant you choose as a module of PyTorch.

The examples build on one another; run them in order. All inputs here have a mean of 3 and a spread of 2:

```python
import numpy as np

rng = np.random.default_rng(42)


def batch(mean=3.0, spread=2.0):
    """256 samples of 4 features."""
    return mean + spread * rng.standard_normal((256, 4))
```

## 1. Relative to the threshold

`ThresholdDependentBN` (Zheng et al.) scales the normalised input to the threshold. The share of the inputs that
reach it is then nearly the same for every threshold:

```python
from sc_neurocore.spike_norm import ThresholdDependentBN

for threshold in (0.5, 1.0, 5.0):
    norm = ThresholdDependentBN(n_features=4, threshold=threshold)
    out = norm.forward(batch(), training=True)
    print(f"threshold {threshold}: spread {out.std():.2f}, above it {np.mean(out >= threshold):.0%}")
```

```text
threshold 0.5: spread 0.50, above it 15%
threshold 1.0: spread 1.00, above it 16%
threshold 5.0: spread 5.00, above it 15%
```

With `training=True` the layer uses the mean and the variance of the batch and moves its running values a
tenth of the way towards them. With `training=False` it uses the running values:

```python
norm = ThresholdDependentBN(n_features=4)
for _ in range(100):
    norm.forward(batch())
print("running mean:", norm.running_mean.round(1), "variance:", norm.running_var.round(0))
print("one sample:", norm.forward(np.full((1, 4), 3.0), training=False).round(1) + 0.0)
```

```text
running mean: [3.  3.  2.9 3. ] variance: [4. 4. 4. 4.]
one sample: [[0. 0. 0. 0.]]
```

## 2. Statistics for every step

At the start of a stimulus the inputs of a deep layer are small, later they are larger. `PerTimestepBN` (Kim and
Panda) keeps a mean and a variance for each step. `TemporalEffectiveBN` (Duan et al.) keeps one pair for all and
multiplies the result with one factor for each step:

```python
from sc_neurocore.spike_norm import PerTimestepBN, TemporalEffectiveBN

separate = PerTimestepBN(n_features=4, T=3)
shared = TemporalEffectiveBN(n_features=4, T=3)
shared.lambdas[:] = [0.5, 1.0, 1.5]  # learned in a training, set by hand here
for _ in range(100):
    for step in range(3):
        inputs = batch(mean=step)
        separate.forward(inputs, t=step)
        shared.forward(inputs, t=step)

for step in range(3):
    inputs = batch(mean=step)
    a = separate.forward(inputs, t=step, training=False)
    b = shared.forward(inputs, t=step, training=False)
    print(f"step {step}: separate {a.mean():5.2f} ± {a.std():.2f}, shared {b.mean():5.2f} ± {b.std():.2f}")
```

```text
step 0: separate -0.01 ± 0.99, shared -0.26 ± 0.50
step 1: separate -0.00 ± 0.98, shared -0.04 ± 0.98
step 2: separate -0.03 ± 1.00, shared  0.66 ± 1.51
```

The separate statistics remove the change from step to step, the shared ones keep it. A step after the last
one uses the values of the last.

## 3. No work after the training

`MembranePotentialBN` (Guo et al.) normalises the membrane potential just before it is compared with the
threshold. A comparison does not change when both sides are moved and scaled alike, so the whole
normalisation can be moved into the threshold:

```text
gamma * (v - mean) / sqrt(var + eps) + beta >= threshold
v >= (threshold - beta) * sqrt(var + eps) / gamma + mean
```

```python
from sc_neurocore.spike_norm import MembranePotentialBN

norm = MembranePotentialBN(n_features=4, threshold=1.0)
norm.gamma[:] = [0.5, 1.0, 1.5, 2.0]
norm.beta[:] = [0.0, 0.2, 0.0, -0.2]
for _ in range(200):
    norm.forward(batch())

thresholds = norm.fused_threshold()
print("thresholds:", thresholds.round(1))

potential = batch()
spread = np.sqrt(norm.running_var + norm.eps)
normalised = norm.gamma * (potential - norm.running_mean) / spread + norm.beta
print("same spikes:", np.array_equal(potential >= thresholds, normalised >= 1.0))
```

```text
thresholds: [6.9 4.7 4.3 4.2]
same spikes: True
```

In a circuit each neuron gets a threshold of its own and nothing is left to compute. `gamma` must be positive,
otherwise the comparison turns round. `forward` with `training=False` returns the potential as it is, for you to
compare with these thresholds.

## 4. All steps so far

`TemporalAccumulatedBN` (Jiang et al.) stands between the two layers of section 2: it normalises a step with the
mean and the variance of all inputs up to this step. A step then sees what the network has seen, and nothing from
the future:

```python
from sc_neurocore.spike_norm import TemporalAccumulatedBN

norm = TemporalAccumulatedBN(n_features=4, T=3)
for _ in range(100):
    norm.reset()  # a new sample begins
    for step in range(3):
        norm.forward(batch(mean=step, spread=1.0))

norm.reset()
for step in range(3):
    out = norm.forward(batch(mean=step, spread=1.0), training=False)
    print(f"step {step}: {out.mean():5.2f} ± {out.std():.2f}")
```

```text
step 0: -0.01 ± 0.99
step 1:  0.41 ± 0.86
step 2:  0.75 ± 0.79
```

The input rises from step to step, and the output keeps a part of the rise: the third step has a mean of 2, and
the mean of all three is 1. The layer counts the steps itself, so call `reset()` before every sample. Each step
has its own `gammas`, `betas` and `scales`; the output is multiplied by the square of the scale, as in the
authors' program.

## Which one?

| Class | Statistics | After the training |
|-------|------------|--------------------|
| `ThresholdDependentBN` | one mean and variance for each feature | one multiplication and one addition |
| `PerTimestepBN` | one pair for each feature and step | the same, with a table for the steps |
| `TemporalEffectiveBN` | one pair for each feature, one factor for each step | the same |
| `MembranePotentialBN` | one pair for each feature | a threshold for each neuron |
| `TemporalAccumulatedBN` | one pair for each feature and step, from all inputs up to the step | a table for the steps |

The accuracy that a variant brings depends on the network and the data. The papers below compare them on
pictures; the package holds no such measurement of its own.

## Further reading

- [Spike normalisation](../api/spike_norm.md) lists the parameters.
- H. Zheng et al.: Going deeper with directly-trained larger spiking neural networks. AAAI 2021.
- Y. Kim, P. Panda: Revisiting batch normalization for training low-latency deep spiking neural networks from
  scratch. Frontiers in Neuroscience 15, 773954, 2021.
- C. Duan et al.: Temporal effective batch normalization in spiking neural networks. NeurIPS 2022.
- Y. Guo et al.: Membrane potential batch normalization for spiking neural networks. ICCV 2023.
- H. Jiang et al.: TAB: temporal accumulated batch normalization in spiking neural networks. ICLR 2024.
