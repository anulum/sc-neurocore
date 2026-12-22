# Tutorial 83: Network Topology Analysis

Analyse the graph structure of your SNN: small-world coefficient,
modularity, centrality, clustering, path lengths. These metrics predict
network dynamics and inform architecture choices — small-world networks
produce richer dynamics than random graphs.

## Why Topology Matters

The connectivity pattern of an SNN determines its computational
properties more than individual neuron parameters:

| Topology | Dynamics | Computation |
|----------|---------|-------------|
| Random (Erdős-Rényi) | Homogeneous, rapid synchrony | Poor memory, poor separation |
| Small-world (Watts-Strogatz) | Rich dynamics, edge-of-chaos | Good memory + separation |
| Scale-free (Barabási-Albert) | Hub-dominated, fragile | High throughput, low robustness |
| Modular | Community structure | Task-specific subnetworks |

A `Projection` connects its populations at random unless you pass
`topology="small_world"` or another name.

## TopologyAnalyzer

```python
import numpy as np
from sc_neurocore.topology import TopologyAnalyzer

rng = np.random.RandomState(42)

# Random sparse connectivity (100 neurons, 10% connection probability, same in both directions)
pairs = np.triu(rng.random((100, 100)) < 0.1, k=1)
W = (pairs | pairs.T).astype(float)

analyzer = TopologyAnalyzer(W)
report = analyzer.analyze()

print(f"Nodes: {report.n_nodes}")
print(f"Edges: {report.n_edges}")
print(f"Density: {report.density:.3f}")
print(f"Clustering coefficient: {report.clustering_coefficient:.3f}")
print(f"Mean path length: {report.avg_path_length:.2f}")
print(f"Small-world sigma: {report.small_world_sigma:.2f}")
print(f"Modularity: {report.modularity:.3f}")
```

## Key Metrics

| Metric | Formula | What It Means | Optimal for SNN |
|--------|---------|:------------:|:---------------:|
| Clustering (C) | Triangle count / triplet count | Local connectivity density | 0.1–0.3 |
| Mean path (L) | Average shortest-path hops | Global integration | 2–4 hops |
| Small-world (σ) | (C/C_rand) / (L/L_rand) | σ > 1 = small-world | 1.5–5.0 |
| Modularity (Q) | Community structure strength | Q > 0.3 = modular | 0.3–0.6 |
| Degree centrality | Connections / (N-1) | Hub detection | Uniform (no hubs) |
| Betweenness | Fraction of shortest paths through node | Bottleneck detection | Low max |

## Small-World Analysis

Networks with high clustering AND short path lengths are "small-world."
This is the optimal regime for spiking networks:

```python
from sc_neurocore.network.topology import small_world


def matrix(connectivity, n):
    """Turn compressed sparse rows into a square weight matrix."""
    starts, targets, weights = connectivity
    dense = np.zeros((n, n))
    for source in range(n):
        row = slice(starts[source], starts[source + 1])
        dense[source, targets[row]] = weights[row]
    return dense


# Watts-Strogatz small-world
W_sw = matrix(small_world(100, k=10, p_rewire=0.1, weight=1.0), 100)
report_sw = TopologyAnalyzer(W_sw).analyze()

# Compare with the random network from above
for name, result in (("Small-world", report_sw), ("Random", report)):
    print(f"{name}: C={result.clustering_coefficient:.3f}, "
          f"L={result.avg_path_length:.2f}, σ={result.small_world_sigma:.2f}")
```

## Modularity

`report.modularity` is Newman's Q for one partition: each connected component counts as a
community. It is 0 for a connected network and rises when the network falls into separate
parts. The analyser does not search for communities inside a connected network.

## Integration with Studio

The Network Canvas shows populations and projections. The topology
analyser operates on the underlying weight matrix — use it to verify
that your designed connectivity has the desired graph properties.

## References

- Watts & Strogatz (1998). "Collective dynamics of 'small-world'
  networks." Nature 393:440-442.
- Barabási & Albert (1999). "Emergence of Scaling in Random Networks."
  Science 286:509-512.
- Sporns (2011). "Networks of the Brain." MIT Press.

## Interactive Notebook

Run the hands-on notebook: [`notebooks/09_topology_and_dynamics.ipynb`](https://github.com/anulum/sc-neurocore/blob/main/notebooks/09_topology_and_dynamics.ipynb)
