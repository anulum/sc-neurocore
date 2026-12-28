<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 51: Search for a Small Network That Is Good Enough

An architecture search tries many widths of the layers and lengths of the bitstreams and returns the
combinations that no other one beats in both accuracy and energy. `sc_neurocore.nas` does it with an
evolutionary search.

The energy comes from the estimator of [the energy model](../api/energy.md), which computes it from the size of the
layers and the length of the bitstreams. It is an estimate and no measurement. The accuracy comes from a function of
yours. The examples build on one another; run them in order.

## 1. The space

```python
from sc_neurocore.nas import SearchSpace

space = SearchSpace(
    n_inputs=2, n_outputs=2,
    min_layers=1, max_layers=2,
    width_choices=[8, 16, 32, 64],
    L_choices=[32, 64, 128, 256],
)
```

The number of layers includes the output layer, whose width is always `n_outputs`. So the space holds networks without
a hidden layer and networks with one of 8, 16, 32 or 64 neurons.

For each layer the search also draws a neuron model and a largest delay. The estimate counts every neuron as a LIF
neuron and leaves delays out, so they matter only if your accuracy function reads them.

## 2. The accuracy

The function gets one candidate and returns a number between 0 and 1. Here the task is to tell whether a point lies
in two opposite quarters of a square, which no network without a hidden layer can do. The hidden weights are random,
the activations are read from bitstreams of the length to be tried, and the output weights are fitted:

```python
import numpy as np

rng = np.random.default_rng(0)
points, unseen = rng.random((500, 2)), rng.random((500, 2))


def label(x):
    return ((x[:, 0] > 0.5) != (x[:, 1] > 0.5)).astype(int)


def hidden_layer(x, width, length, seed=0):
    """Return the share of ones in the bitstream of each hidden neuron."""
    draw = np.random.default_rng(seed)
    weights, centres = 6 * draw.normal(size=(2, width)), draw.random((2, width))
    probability = 1 / (1 + np.exp(-(x @ weights - np.sum(weights * centres, axis=0))))
    return draw.binomial(length, probability) / length


def accuracy(candidate):
    train, test = points, unseen
    if candidate.n_layers == 2:
        width, length = candidate.layer_widths[0], candidate.bitstream_lengths[0]
        train, test = hidden_layer(train, width, length), hidden_layer(test, width, length)
    train, test = (np.column_stack([x, np.ones(len(x))]) for x in (train, test))
    output, *_ = np.linalg.lstsq(train, np.eye(2)[label(points)], rcond=None)
    return float(np.mean(np.argmax(test @ output, axis=1) == label(unseen)))
```

Without an `accuracy_fn` the search uses a formula that grows with the number of weights and the length of the
bitstreams. It knows nothing about your task and only lets you try the search out.

## 3. Search

```python
from sc_neurocore.nas import nas

result = nas(
    space, target="artix7", population_size=20, generations=10, accuracy_fn=accuracy, seed=1,
)
print(result.total_evaluations, "evaluations")

for candidate in result.pareto_front:
    widths, lengths = str(candidate.layer_widths), str(candidate.bitstream_lengths)
    print(f"widths {widths:8} lengths {lengths:10} accuracy {candidate.fitness_accuracy:.2f}, "
          f"{candidate.fitness_luts:5} LUTs, {candidate.fitness_multipliers:3} multipliers, "
          f"{candidate.fitness_energy_nj:.2f} nJ")
```

```text
220 evaluations
widths [32, 2]  lengths [256, 32]  accuracy 0.95,  6378 LUTs, 136 multipliers, 3.26 nJ
widths [32, 2]  lengths [64, 32]   accuracy 0.95,  6378 LUTs, 136 multipliers, 1.12 nJ
widths [32, 2]  lengths [32, 32]   accuracy 0.92,  6378 LUTs, 136 multipliers, 0.76 nJ
widths [16, 2]  lengths [64, 32]   accuracy 0.88,  3489 LUTs,  72 multipliers, 0.61 nJ
widths [8, 2]   lengths [128, 32]  accuracy 0.85,  2044 LUTs,  40 multipliers, 0.59 nJ
widths [16, 2]  lengths [32, 32]   accuracy 0.85,  3489 LUTs,  72 multipliers, 0.42 nJ
widths [8, 2]   lengths [64, 32]   accuracy 0.83,  2044 LUTs,  40 multipliers, 0.36 nJ
widths [8, 2]   lengths [32, 32]   accuracy 0.82,  2044 LUTs,  40 multipliers, 0.24 nJ
widths [2]      lengths [32]       accuracy 0.48,   616 LUTs,   8 multipliers, 0.04 nJ
```

Every candidate is evaluated once: 20 in the first generation, which is drawn at random, and 20 new ones in each of the
ten that follow. When several candidates have the same accuracy and the same energy, the front holds one of them.

A candidate that needs more LUTs or multipliers than the target has, or than `max_luts` and `max_multipliers`, never
stands in the front. The search still uses it as a parent, because a smaller one may come from it. The front is empty
when nothing fits. Every neuron takes four multipliers and an Artix-7 100T has 240, so no network with 64 hidden
neurons is in the front here, although its look-up tables would fit.

## 4. Choose

`best_accuracy()` and `best_efficiency()` return the two ends of the front. The choice between them is yours, for
example the cheapest network that is right in nine of ten cases:

```python
from sc_neurocore.energy import estimate

good = [candidate for candidate in result.pareto_front if candidate.fitness_accuracy >= 0.9]
chosen = min(good, key=lambda candidate: candidate.fitness_energy_nj)
print("widths:", chosen.layer_widths, "lengths:", chosen.bitstream_lengths)

report = estimate(
    chosen.layer_sizes, target="artix7", bitstream_length=int(np.mean(chosen.bitstream_lengths)),
)
print(f"{report.total_luts} LUTs, {report.total_multipliers} multipliers, fits: {report.fits_on_target}")
```

```text
widths: [32, 2] lengths: [32, 32]
6378 LUTs, 136 multipliers, fits: True
```

The estimate takes one length for the whole network, the mean of the layers, as the search does.

The chosen accuracy is a little too good: the search has compared hundreds of candidates on the same points and kept
the luckiest. Test the chosen network on points that it has not seen.

## Further reading

- [Hardware-aware search](../api/nas.md) lists the parameters. The package has two further searches: one that also
  chooses how the bitstreams are decorrelated, and one that learns the lengths by gradient descent.
- [Tutorial 72: Energy Accounting](72_energy_accounting.md) counts the energy from recorded spikes.
- K. Deb, A. Pratap, S. Agarwal, T. Meyarivan: A fast and elitist multiobjective genetic algorithm: NSGA-II. IEEE
  Transactions on Evolutionary Computation 6, 182–197, 2002.
