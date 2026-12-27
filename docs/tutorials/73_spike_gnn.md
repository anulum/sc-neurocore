<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 73: Spikes on a Graph

A graph network lets every node of a graph see the features of its neighbours: sensors that stand close to each
other, atoms with a bond, roads that meet. `SpikeGraphConv` does this in one round and answers with spike
counts, and `SpikeGNNLayer` puts several rounds behind one another.

The examples build on one another; run them in order.

## 1. One round

A round has `T` steps. In each step every node does three things:

1. It sends a spike for each of its features, with the feature as the probability, 0 to 1.
2. It takes the mean of the spikes of all neighbours. Its own spikes are not part of it.
3. It multiplies the mean with the weight matrix and adds the result to the potential of its neurons, one for
   each output. A neuron fires at the threshold.

The result is the number of times each neuron has fired. With one feature and a weight of 1 you can follow a
signal along a chain of six nodes:

```python
import numpy as np
from sc_neurocore.spike_gnn import SpikeGraphConv

chain = np.zeros((6, 6))
for node in range(5):
    chain[node, node + 1] = chain[node + 1, node] = 1

conv = SpikeGraphConv(in_features=1, out_features=1)
conv.W[:] = 1.0
signal = np.zeros((6, 1))
signal[0] = 1.0  # only the first node has something to say
for number in range(1, 4):
    counts = conv.forward(signal, chain, T=100)
    print(f"round {number}: {counts[:, 0].astype(int)}")
    signal = counts / counts.max()
```

```text
round 1: [ 0 45  0  0  0  0]
round 2: [100   0  45   0   0   0]
round 3: [ 0 67  0 17  0  0]
```

After round `k` the signal has moved at most `k` nodes. It jumps to and fro, because a node hears its
neighbours and not itself. Put ones on the diagonal of the matrix when a node should keep its own features.

## 2. The threshold

The potential keeps `exp(-1 / tau_mem)` of its value from step to step and loses the threshold with a spike. A
higher threshold gives fewer spikes:

```python
rng = np.random.default_rng(42)
graph = (rng.random((20, 20)) < 0.3).astype(float)
features = rng.random((20, 16))
for threshold in (4.0, 2.0, 1.0, 0.5):
    counts = SpikeGraphConv(16, 8, threshold=threshold).forward(features, graph, T=100)
    print(f"threshold {threshold}: {counts.mean():4.1f} spikes for each neuron, {np.mean(counts == 0):.0%} silent")
```

```text
threshold 4.0:  1.5 spikes for each neuron, 76% silent
threshold 2.0:  4.7 spikes for each neuron, 74% silent
threshold 1.0: 10.7 spikes for each neuron, 74% silent
threshold 0.5: 20.1 spikes for each neuron, 73% silent
```

About three quarters of the neurons stay silent at every threshold. Their weights add up to a negative input for
these features, which are all positive, and a neuron cannot fire below zero.

## 3. Do the neighbours help?

Here 120 nodes belong to three groups. Nodes of one group are connected more often, and their 16 features
are noisy copies of one pattern. The first half of the nodes is known; every other node is given to the group
with the nearest mean:

```python
rng = np.random.default_rng(0)
groups = np.arange(120) % 3
same = groups[:, None] == groups
graph = np.triu(rng.random((120, 120)) < np.where(same, 0.15, 0.01), 1)
graph = (graph | graph.T).astype(float)
features = rng.random((3, 16))[groups] + 0.8 * rng.standard_normal((120, 16))
features = features.clip(0, 1)


def share_found(values):
    means = np.stack([values[:60][groups[:60] == group].mean(axis=0) for group in range(3)])
    distances = ((values[60:, None] - means) ** 2).sum(axis=2)
    return np.mean(distances.argmin(axis=1) == groups[60:])


conv = SpikeGraphConv(in_features=16, out_features=32, seed=1)
print(f"features of the node:        {share_found(features):.0%}")
print(f"spikes from its neighbours:  {share_found(conv.forward(features, graph, T=64)):.0%}")
neighbours = graph @ features / graph.sum(axis=1, keepdims=True).clip(1)
print(f"mean of the neighbours:      {share_found(neighbours):.0%}")
```

```text
features of the node:        75%
spikes from its neighbours:  90%
mean of the neighbours:      98%
```

The neighbours help because they average the noise away. The spikes lose a part of that: they are few, and
the weights are random. The plain mean is the measure that a graph network has to beat.

## 4. Several rounds

```python
from sc_neurocore.spike_gnn import SpikeGNNLayer

network = SpikeGNNLayer(layer_dims=[16, 32, 3], T=64)
output = network.forward(features, graph)
print("rounds:", network.n_layers, "output:", output.shape, "largest:", output.max())
```

```text
rounds: 2 output: (120, 3) largest: 1.0
```

After each round the counts are divided by the largest one, so the output lies between 0 and 1.
`graph_classify` adds the output of all nodes and returns the number of the largest sum.

The weights are drawn from `seed` and stay as they are: the package has no training for them. The
matrices are in `network.convs[number].W`, one row for each output, so you can train them elsewhere and put
them in. There is no export of a graph network to NIR or to an FPGA.

## Further reading

- [Spiking graph networks](../api/spike_gnn.md) lists the parameters.
- [Tutorial 38: From ANN to SNN](38_ann_to_snn_conversion.md) carries trained weights over to spikes.
- Z. Zhu et al.: Spiking graph convolutional networks. IJCAI 2022.
