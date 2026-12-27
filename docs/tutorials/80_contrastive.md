<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 80: Learn From Data Without Labels

This tutorial shows two ways in which a spiking network can learn from data without labels. The first shows a
network two changed copies of one sample and asks that their answers resemble each other more than those of
different samples. The second shows it real and spoilt samples and asks that the real ones cause more activity.
`sc_neurocore.contrastive` has the measure of the first and a learning rule for the second, both in NumPy.

The examples build on one another; run them in order.

## 1. Do two views of a sample belong together?

`SpikeContrastiveLoss` takes two batches of spike rates, one row for each sample. Row `i` of both must come
from the same sample. It compares the direction of each row of the first batch with all rows of the second,
and is the smaller the more clearly the right one stands out:

```python
import numpy as np
from sc_neurocore.contrastive import SpikeContrastiveLoss

rng = np.random.default_rng(0)
rates = rng.random((16, 64))
changed = (rates + 0.1 * rng.standard_normal(rates.shape)).clip(0, 1)
others = rng.random((16, 64))

for temperature in (0.5, 0.1):
    loss = SpikeContrastiveLoss(temperature=temperature)
    print(f"temperature {temperature}: same samples {loss.compute(rates, changed):.2f}, "
          f"other samples {loss.compute(rates, others):.2f}")
print(f"guessing: {np.log(16):.2f}")
```

```text
temperature 0.5: same samples 2.36, other samples 2.76
temperature 0.1: same samples 0.99, other samples 2.73
guessing: 2.77
```

The logarithm of the batch size is the loss of an encoder that cannot tell the samples apart. Compare with
it, and only between batches of one size.

Spike rates are never negative, so all rows point into a similar direction and even the right pairs come out
near the value of guessing. Two things help: a lower `temperature`, and taking the mean rate of each neuron
away first:

```python
loss = SpikeContrastiveLoss(temperature=0.5)
print(f"rates as they are:  {loss.compute(rates, changed):.2f}")
print(f"without their mean: {loss.compute(rates - rates.mean(axis=0), changed - changed.mean(axis=0)):.2f}")
```

```text
rates as they are:  2.36
without their mean: 1.12
```

`compute` returns a number and no gradient. It serves to judge an encoder. To train one, write the same formula
in PyTorch: it is the cross entropy of the similarities divided by the temperature, with sample `i` as the right
class of row `i`. [Tutorial 57](57_spike_augmentation.md) shows how to make the changed copies.

## 2. More activity for real samples

`CSDPRule` changes the weights of one layer from the activity before and behind it. A real sample strengthens
the connections between active neurons, a spoilt one weakens them, and both the more the worse the layer judges
the sample. Its judgement is the goodness, the sum of the squared activities:

```text
p = 1 / (1 + exp(threshold - goodness))        the layer takes the sample for a real one

real:    W += lr * (1 - p) * post * pre^T - decay * W
spoilt:  W -= lr * p * post * pre^T
```

Here the samples are four noisy patterns, and a spoilt sample is a real one with its pixels in random order. The
threshold is 10, the default:

```python
from sc_neurocore.contrastive import CSDPRule

patterns = rng.random((4, 64)) < 0.3


def real(number):
    chosen = patterns[rng.integers(0, 4, number)]
    return 0.9 * chosen + 0.1 * rng.random((number, 64))


def spoilt(number):
    return rng.permuted(real(number), axis=1)


def answer(weights, sample):
    return (weights @ sample).clip(0, 1)


rule = CSDPRule(lr=0.01, decay=0.001)
weights = 0.1 * rng.standard_normal((32, 64))
for step in range(1001):
    if step in (0, 100, 300, 1000):
        good, bad = (
            np.mean([rule.goodness(answer(weights, sample)) for sample in make(200)])
            for make in (real, spoilt)
        )
        print(f"after {step:4} steps: real {good:4.1f}, spoilt {bad:4.1f}")
    x, y = real(1)[0], spoilt(1)[0]
    weights = rule.contrastive_step(
        weights, pos_pre=x, pos_post=answer(weights, x), neg_pre=y, neg_post=answer(weights, y)
    )
```

```text
after    0 steps: real  3.0, spoilt  2.8
after  100 steps: real 12.3, spoilt  6.4
after  300 steps: real 13.5, spoilt  4.6
after 1000 steps: real 13.7, spoilt  2.8
```

At first the layer takes nothing for real, so real samples strengthen it and both values grow. As soon as the
goodness of a real sample is above the threshold, it changes little, and the spoilt samples pull their own value
down. The rule needs the activity before and behind a connection and the goodness of the layer: no error comes back
from later layers.

The threshold has to fit the layer. With 32 neurons that reach at most 1 the goodness cannot exceed 32. A
threshold near zero lets every sample pass for real, and with a threshold out of reach no answer is ever good
enough, so real samples go on strengthening the weights. The paper uses 10 and takes a trace of the spikes as the
activity behind the connection; you choose what you hand over as `post`.

## 3. From there to a classifier

Labels come in at the end. Keep the weights, compute the answers for the few samples with labels, and train a
readout on them, for instance with the least squares of [Tutorial 74](74_reservoir.md). Compare it with a readout on
the same layer with random weights. That is the test that tells whether the training without labels was
worth it.

## Further reading

- [Contrastive learning](../api/contrastive.md) lists the parameters.
- T. Chen et al.: A simple framework for contrastive learning of visual representations. ICML 2020.
- G. Hinton: The forward-forward algorithm: some preliminary investigations. arXiv:2212.13345, 2022.
- A. G. Ororbia: Contrastive signal-dependent plasticity: self-supervised learning in spiking neural circuits.
  Science Advances 10, 2024.
