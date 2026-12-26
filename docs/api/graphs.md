# Graphs

Graph neural network layer for features on the nodes of a graph.

- `StochasticGraphLayer` — GNN convolution. Takes an adjacency matrix and per-node
  feature vectors, averages the features of the neighbours, weights them and applies
  `tanh`. Any adjacency matrix will do.

*Correction, 26 December 2026.* This class computes with floating-point numbers. The
page said before that its messages pass as bitstreams. That is what `forward_sc` of
`sc_neurocore_engine.graphs.StochasticGraphLayer` does; the `forward` methods of both
classes give the same values.

```python
import numpy as np
from sc_neurocore.graphs import StochasticGraphLayer

adj = (np.random.rand(20, 20) > 0.7).astype(float)
np.fill_diagonal(adj, 0)
layer = StochasticGraphLayer(adj_matrix=adj, n_features=16)
features = np.random.rand(20, 16)
output = layer.forward(features)
```

::: sc_neurocore.graphs.gnn
    options:
      show_root_heading: true
