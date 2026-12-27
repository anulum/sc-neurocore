# Spike GNN — Graph Neural Networks with Spike Messages

Each node of a graph sends spikes to its neighbours, and its neurons fire for what they hear. The weights are
random; there is no training and no export to hardware.

## One round

`SpikeGraphConv.forward` repeats three steps `T` times, with `a = exp(-1 / tau_mem)`:

1. **Send:** `sent = random < X`, a spike for every feature with the feature as its probability.
2. **Average:** `message = (A @ sent) / degree`, the mean over the neighbours. A node without neighbours gets zero.
3. **Fire:** `v = a * v + message @ W.T`; a neuron at the threshold counts a spike and loses the threshold.

It returns the counts with the shape `(nodes, out_features)`. The spikes are drawn from the seed of the layer, so
the same call gives the same counts.

`SpikeGNNLayer` runs several rounds and divides the counts of each by the largest one. `graph_classify` sums the
last output over all nodes and returns the number of the largest sum.

## Parameters

`SpikeGraphConv`:

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `in_features` | (required) | Features of a node, values from 0 to 1 |
| `out_features` | (required) | Neurons for each node |
| `threshold` | 1.0 | Potential at which a neuron fires |
| `tau_mem` | 10.0 | Time constant of the leak in steps |
| `seed` | 42 | Seed of the weights and of the spikes sent |

`SpikeGNNLayer`:

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `layer_dims` | (required) | Features of the input, of every round between, of the output |
| `threshold` | 1.0 | Threshold in every round |
| `T` | 8 | Steps in every round |

## Usage

```python
from sc_neurocore.spike_gnn.spike_gnn import SpikeGraphConv, SpikeGNNLayer
import numpy as np

# One round
conv = SpikeGraphConv(in_features=16, out_features=8)
adj = np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]])
features = np.random.rand(3, 16)
output = conv.forward(features, adj, T=8)  # spike counts, shape (3, 8)

# Several rounds and one answer for the graph
gnn = SpikeGNNLayer(layer_dims=[16, 8, 4], threshold=1.0, T=8)
label = gnn.graph_classify(features, adj)
print(f"Predicted class: {label}")
```

**Compare:** Z. Zhu et al., Spiking graph convolutional networks, IJCAI 2022. There the features are averaged
first and the mean is turned into spikes; one network averages several times before one layer of neurons.

See [Tutorial 73: Spike GNN](../tutorials/73_spike_gnn.md).

::: sc_neurocore.spike_gnn
    options:
      show_root_heading: true
