<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 19: Stochastic Computing Theory

This tutorial derives the precision of stochastic computing (SC) and checks each statement with a
short calculation. It needs basic probability theory and [Tutorial 01](01_stochastic_computing_fundamentals.md).

The examples build on one another; run them in order.

## 1. A bitstream is an estimator

A stream of L independent bits, each 1 with probability p, represents p by its mean:

$$\hat p = \frac{1}{L}\sum_i b_i, \qquad E[\hat p] = p, \qquad
\sigma(\hat p) = \sqrt{\frac{p(1-p)}{L}}.$$

```python
import numpy as np

generator = np.random.default_rng(0)
for length in (64, 256, 1024, 4096):
    means = generator.binomial(length, 0.5, size=100_000) / length
    print(f"L={length:4d}: measured {means.std():.4f}, formula {0.5 / np.sqrt(length):.4f}")
```

```text
L=  64: measured 0.0622, formula 0.0625
L= 256: measured 0.0313, formula 0.0312
L=1024: measured 0.0157, formula 0.0156
L=4096: measured 0.0078, formula 0.0078
```

The error is largest at p = 0.5 and halves when the stream becomes four times as long. The sample
mean reaches the Cramér-Rao bound p(1-p)/L, so no other estimate from the same independent bits is
more precise.

## 2. AND multiplies independent streams

For independent streams P(A ∧ B) = p_a p_b: the result is a stream with exactly that probability,
and only its finite length causes an error. For dependent streams

$$P(A \wedge B) = p_a p_b + \rho\,\sqrt{p_a(1-p_a)\,p_b(1-p_b)}$$

with their correlation ρ. Two streams made from the same random numbers give the smaller of the two
probabilities instead of the product:

```python
length = 100_000
first, second = generator.random(length), generator.random(length)
print(f"independent: {np.mean((first < 0.7) & (second < 0.4)):.2f}, product 0.28")
print(f"same numbers: {np.mean((first < 0.7) & (first < 0.4)):.2f}, minimum 0.40")
```

```text
independent: 0.28, product 0.28
same numbers: 0.40, minimum 0.40
```

## 3. A multiplexer adds

A multiplexer whose select stream is 1 with probability 1/2 passes a bit of A or of B, so its
output has the probability (p_a + p_b)/2. With N inputs and a uniform selection it is the mean of
all N. The sum never overflows, but the scale factor 1/N makes the result small against the noise
for many inputs:

```python
select = generator.random(length) < 0.5
output = np.where(select, first < 0.7, second < 0.4)
print(f"multiplexer: {output.mean():.2f}, mean 0.55")
```

```text
multiplexer: 0.55, mean 0.55
```

`VectorizedSCLayer` does not use a multiplexer. It counts the ones of every product and returns the
sum over the inputs, which avoids the scale factor.

## 4. Noise from layer to layer

A layer that receives an uncertain value passes the uncertainty on and adds its own. How much
arrives at the output depends on the weights, so measure it for your network. Here the layers have
32 neurons with random weights between 0 and 1. Their output is divided by the number of inputs
before it is encoded again; a sum that is only clipped to 1 would saturate:

```python
from sc_neurocore import VectorizedSCLayer

def relative_noise(depth, length):
    """Standard deviation over 200 runs divided by the mean, for one output neuron."""
    layers = [
        VectorizedSCLayer(n_inputs=32, n_neurons=32, length=length, seed=number)
        for number in range(depth)
    ]
    outputs = []
    for _ in range(200):
        values = np.full(32, 0.5)
        for layer in layers:
            values = layer.forward(values) / layer.n_inputs
        outputs.append(values[0])
    return np.std(outputs) / np.mean(outputs)

for depth in (1, 2, 4):
    print(f"{depth} layers: {relative_noise(depth, 256):.3f} at L=256, "
          f"{relative_noise(depth, 1024):.3f} at L=1024")
```

```text
1 layers: 0.015 at L=256, 0.008 at L=1024
2 layers: 0.027 at L=256, 0.015 at L=1024
4 layers: 0.075 at L=256, 0.037 at L=1024
```

## 5. XNOR multiplies signed values

Bipolar encoding represents x between -1 and 1 by a stream with p = (x + 1)/2. The XNOR of two
independent streams is 1 with probability p_a p_b + (1 - p_a)(1 - p_b), which is the encoding of
x_a x_b:

```python
x_a, x_b = -0.5, 0.6
same = (first < (x_a + 1) / 2) == (second < (x_b + 1) / 2)
print(f"XNOR: {2 * same.mean() - 1:.2f}, product {x_a * x_b:.2f}")
```

```text
XNOR: -0.30, product -0.30
```

## 6. How much a stream says

The number of ones in a stream has only L + 1 possible values, so a stream carries at most
log₂(L + 1) bits about its probability. Because of the noise it carries less. For a probability
that is uniformly distributed the mutual information follows from the binomial distribution:

```python
from scipy.stats import binom

def information(length):
    """Bits that the number of ones tells about a uniformly distributed probability."""
    p = (np.arange(2000) + 0.5) / 2000
    return np.log2(length + 1) - np.mean(binom.entropy(length, p)) / np.log(2)

for length in (16, 256, 4096):
    print(f"L={length:4d}: at most {np.log2(length + 1):.1f} bits, {information(length):.1f} with noise")
```

```text
L=  16: at most 4.1 bits, 1.5 with noise
L= 256: at most 8.0 bits, 3.4 with noise
L=4096: at most 12.0 bits, 5.4 with noise
```

Sixteen times the length adds two bits. A binary number needs one more wire per bit, but its
multiplier grows with the square of the word length, while an SC multiplier stays a single gate.

## 7. Low-discrepancy sequences

The bits need not be random. Comparing p with evenly distributed thresholds gives a mean that is
wrong by at most about 1/L. Two different dimensions of a Sobol sequence do this for a product as
well:

```python
from scipy.stats import qmc

def worst(length, thresholds):
    """Largest error of the AND product over a grid of 81 pairs of probabilities."""
    grid = np.arange(1, 10) / 10
    return max(
        abs(np.mean((thresholds[:, 0] < p) & (thresholds[:, 1] < q)) - p * q)
        for p in grid
        for q in grid
    )

for length in (64, 256, 1024):
    sobol = qmc.Sobol(d=2, scramble=False).random(length)
    print(f"L={length:4d}: random {worst(length, generator.random((length, 2))):.3f}, "
          f"Sobol {worst(length, sobol):.3f}")
```

```text
L=  64: random 0.161, Sobol 0.032
L= 256: random 0.055, Sobol 0.008
L=1024: random 0.027, Sobol 0.003
```

The error of the Sobol pair falls almost as fast as 1/L. The price is that the streams must stay
aligned: use different dimensions for the operands of every product, and do not feed the result
into a circuit that assumes independent random bits.

## Further reading

- Gaines, B. R. (1969): Stochastic computing systems. *Advances in Information Systems Science* 2.
- Alaghi, A. and Hayes, J. P. (2013): Survey of stochastic computing. *ACM Transactions on Embedded
  Computing Systems* 12(2s).
- [Tutorial 18: Ensembles of SC Networks](18_ensemble_methods.md)
