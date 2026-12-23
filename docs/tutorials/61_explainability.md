# Tutorial 61: SNN Explainability

Which input spikes does an output of a spiking network rest on? The package
has three ways to ask. Two of them run your network again and again with a
part of the input taken away; the first one only reads the weights.

| Class | Question | Runs of the network | Scores |
|-------|----------|---------------------|--------|
| `SpikeAttributor` | How strong are the weight paths from this spike to the output? | none | one per input spike |
| `TemporalSaliency` | How much does the output change without this spike? | one per input spike, and one more | one per input spike |
| `CausalImportance` | How much does the output change without this input neuron? | one per input neuron, and one more | one per input neuron |

All scores are absolute values and are scaled so that the largest is one.
Compare scores within one result, not between two results.

## A small network

Two layers of leaky integrate-and-fire neurons, written out so that every
step can be seen. Only the first two input neurons have a path to output
neuron 0, and only the last two have one to output neuron 1:

```python
import numpy as np

rng = np.random.default_rng(42)
input_spikes = (rng.random((40, 4)) < 0.3).astype(float)  # (T, N_input)

# Each matrix has the shape (n_out, n_in).
w_hidden = np.array([[0.9, 0.5, 0.0, 0.0],
                     [0.0, 0.0, 0.4, 0.9]])
w_output = np.array([[1.0, 0.0],
                     [0.0, 1.0]])


def lif_layer(spikes, weights, decay=0.9, threshold=1.0):
    """Return the spikes of one layer for the spikes of the layer before."""
    v = np.zeros(weights.shape[0])
    fired = np.zeros((len(spikes), weights.shape[0]))
    for t, row in enumerate(spikes):
        v = decay * v + weights @ row
        fired[t] = v >= threshold
        v = v - threshold * fired[t]
    return fired


def network(spikes):
    """Return the number of spikes of each output neuron."""
    return lif_layer(lif_layer(spikes, w_hidden), w_output).sum(axis=0)


print(f"Output spikes: {network(input_spikes)}")
```

## Spike attribution

```python
from sc_neurocore.explain import SpikeAttributor

attributor = SpikeAttributor(decay=0.95)
result = attributor.attribute(input_spikes, [w_hidden, w_output], output_neuron=0)

for t, n, score in result.top_k(5):
    print(f"t={t:2d}, input neuron {n}: {score:.3f}")

per_neuron = result.importance_map.sum(axis=0)
per_step = result.importance_map.sum(axis=1)
print(f"Sum per input neuron: {per_neuron.round(2)}")  # neurons 2 and 3 have none
print(f"Step with the largest sum: {per_step.argmax()}")
```

The score of a spike at timestep `t` of input neuron `i` for output neuron `k`
is

```text
score[t, i] = spikes[t, i] * decay^(T - 1 - t) * (|W_last| · … · |W_first|)[k, i]
```

before the scaling. The product of the absolute weight matrices adds up all
paths from `i` to `k`. The network itself is not run, so thresholds, resets
and the spikes of the hidden layers play no part, and an inhibitory weight
counts like an excitatory one of the same size.

## Temporal saliency

```python
from sc_neurocore.explain import TemporalSaliency

saliency = TemporalSaliency(run_fn=network).explain(input_spikes, output_neuron=0)
print(saliency.summary())

without_effect = (input_spikes > 0) & (saliency.importance_map == 0)
print(f"Spikes that change nothing alone: {without_effect.sum()} of {int(input_spikes.sum())}")
```

`run_fn` takes spikes of shape `(T, N_input)` and returns one value for each
output neuron. It must give the same answer for the same spikes: a network
that draws random numbers needs a fixed seed in every call, otherwise the
scores show its noise.

A spike without effect alone can still matter together with others, because
only one spike is taken away at a time.

## Causal importance

```python
from sc_neurocore.explain import CausalImportance

causal = CausalImportance(run_fn=network).explain(input_spikes, output_neuron=0)
print(f"Importance per input neuron: {causal.importance_map[0].round(2)}")
```

The map has the shape `(1, N_input)`. Neurons 2 and 3 have an importance of
zero for output neuron 0, as the weights say.

## Which one to use

- The attribution costs one matrix product per layer. Use it to compare the
  wiring of inputs, not to state why the network fired.
- The saliency measures the network that you pass in. Its time grows with the
  number of input spikes.
- The causal importance answers for a whole input neuron and needs fewer runs
  when there are more spikes than neurons.

## References

- E. Nguyen, M. Nauta, G. Englebienne and C. Seifert (2023). "Feature
  Attribution Explanations for Spiking Neural Networks."
  [arXiv:2311.02110](https://arxiv.org/abs/2311.02110). Their method also uses
  the spikes of the hidden layers; `SpikeAttributor` does not.
