# Network Topology Analysis

**Module:** `sc_neurocore.topology`
**Source:** `src/sc_neurocore/topology/analyzer.py`

This module is **not** `sc_neurocore.network.topology`, the connectivity
generators documented in [`api/network.md`](network.md) §6.

This page covers the **post-hoc graph metrics** for an SNN
connectivity matrix: clustering coefficient, average path length,
small-world sigma, degree statistics, hub identification, degree
assortativity. The connectivity-generator side (Erdős–Rényi,
Watts–Strogatz, Barabási–Albert, ring, grid, all-to-all) lives
in a different module and is documented separately.

---

## 1. Public surface

`sc_neurocore.topology.__init__` re-exports 2 symbols:

| Symbol | Source | Role |
|--------|--------|------|
| `TopologyAnalyzer` | `analyzer.py` | Stateful analyser bound to one adjacency matrix |
| `TopologyReport` | `analyzer.py` | Dataclass holding all computed metrics |

### Naming caveat

The two `topology` modules in sc-neurocore have nothing to do with
each other beyond sharing a word:

| Module | Purpose |
|--------|---------|
| `sc_neurocore.topology` (this page) | Graph metrics on a given adjacency matrix |
| `sc_neurocore.network.topology` | Connectivity generators (random, small-world, ring, grid, …) |

If you want to **generate** connectivity, use
`network.topology`. If you want to **measure** an existing
connectivity matrix, use this module. The docstrings of both modules
name the other one.

---

## 2. `TopologyReport`

```python
@dataclass
class TopologyReport:
    n_nodes: int = 0
    n_edges: int = 0
    density: float = 0.0
    clustering_coefficient: float = 0.0
    avg_path_length: float = 0.0
    small_world_sigma: float = 0.0
    degree_mean: float = 0.0
    degree_std: float = 0.0
    degree_max: int = 0
    modularity: float = 0.0
    assortativity: float = 0.0
    hub_neurons: list[int] = field(default_factory=list)

    def summary(self) -> str: ...
```

A POD struct populated by `TopologyAnalyzer.analyze()`. The
`summary()` method returns a 4-line human-readable banner that
includes the small-world flag (sigma > 1 → "YES").

`modularity` is Newman's Q for the partition into connected
components, see §3.4.

---

## 3. `TopologyAnalyzer`

```python
class TopologyAnalyzer:
    def __init__(self, adjacency: np.ndarray, directed: bool = False, n_path_samples: int = 100):
        self.adj = (np.abs(adjacency) > 1e-10).astype(np.float64)
        np.fill_diagonal(self.adj, 0)
        self.directed = directed
        self.n_path_samples = n_path_samples
        self.N = self.adj.shape[0]

    def analyze(self) -> TopologyReport: ...
```

The constructor binarises the input adjacency at threshold `1e-10`
(any non-zero entry becomes an edge) and zeros the diagonal (no
self-loops). The matrix is stored as `float64`; the `directed`
flag controls how undirected metrics symmetrise it during
analysis.

### 3.1 What `analyze()` populates

| Field | Algorithm | Cost (N nodes, k = mean degree) |
|-------|-----------|-------------------------------:|
| `n_nodes` | `adj.shape[0]` | O(1) |
| `n_edges` | `int(adj.sum()) // (1 if directed else 2)` | O(N²) |
| `density` | `n_edges / max_edges` | O(1) after edge count |
| `clustering_coefficient` | `_clustering()` — local Watts–Strogatz coefficient averaged over nodes | O(N · k³) |
| `avg_path_length` | `_avg_path_length()` — BFS from the first `S = min(n_path_samples, N)` nodes | O(S · (N + E)) |
| `degree_mean` / `_std` / `_max` | `adj.sum(axis=1)` | O(N²) |
| `hub_neurons` | top-5 by degree, the first five of `np.argsort(-degrees)` | O(N log N) |
| `small_world_sigma` | `(C/C_rand) / (L/L_rand)` per Humphries & Gurney 2008 | O(1) after C and L |
| `assortativity` | `np.corrcoef` over edge endpoints' degrees | O(E) |
| `modularity` | Newman 2006 Q with connected-components partition | O(N²) for the dense matrix step |

`C_rand` and `L_rand` are the Erdős–Rényi expected values:

- `C_rand ≈ k / N`
- `L_rand ≈ ln(N) / ln(k)`

with `k = max(degree_mean, 1)` and divide-by-zero guards for small
graphs. Sigma > 1 indicates small-world structure (high clustering
relative to random, with comparable path length).

### 3.2 Sampled BFS for `avg_path_length`

`_avg_path_length` samples up to `self.n_path_samples` source
nodes rather than running an all-pairs BFS:

```python
cap = self.n_path_samples if self.n_path_samples > 0 else self.N
for src in range(min(self.N, cap)):
    dist = self._bfs(A, src)
    ...
```

The constructor accepts `n_path_samples: int = 100`. For
`N <= n_path_samples` the result is the true all-pairs average;
for larger graphs it samples the first `n_path_samples` source
nodes deterministically. Pass `n_path_samples=0` to disable the
cap and force full all-pairs (expensive at N >> 100).

### 3.3 Directed-graph handling

For `directed=True`, the constructor still zeroes the diagonal and
binarises, but `_clustering` and `_avg_path_length` symmetrise the
matrix internally via `np.maximum(adj, adj.T)`. This means
clustering and path length are computed on the **undirected
projection** even for directed input — a deliberate simplification.
Truly directed metrics (in/out degree, motif counts, weakly vs
strongly connected components) are not provided.

### 3.4 `modularity`

`analyze()` scores the partition into connected components of the
undirected projection: each component is its own community.

```text
Q = (1 / 2m) · Σ_ij [A_ij − (k_i · k_j) / 2m] · δ(c_i, c_j)
```

A connected graph therefore always scores 0; the value measures how the
graph falls apart, not the best split of a connected one.

`tests/test_graph_topology_modularity.py` checks:

- single complete graph K₅ → Q = 0.0 (no community structure)
- two disjoint K₅ cliques → Q = 0.5 (Newman 2006 example)
- three equal disjoint cliques → Q = 2/3 (theoretical maximum 1 − 1/k)
- empty graph → Q = 0.0

The dense `(A − expected)` step costs O(N²): acceptable for
N ≤ 10³, slow above.

---

## 4. Performance — measured

Hardware: Intel i5-11600K, 32 GB DDR4, Python 3.12.3, NumPy 2.2.6.
Random Erdős–Rényi graph at p=0.1, undirected, single
`analyzer.analyze()` call:

| N | density | `analyze` wall |
|---:|--------:|---------------:|
| 50 | 0.096 | 25.4 ms |
| 200 | 0.098 | 238.4 ms |
| 500 | 0.099 | 1 065.9 ms |

Scaling: roughly `O(N²·k)` where `k = N·p`, dominated by the
`_clustering` per-node sub-graph extraction and the `_bfs` inner
loop on the sampled source nodes. The default cap at 100 BFS sources keeps
path-length cost from blowing up but introduces sampling noise
above N ≈ 100.

---

## 5. Pipeline wiring

| Surface | How it's wired | Verifier |
|---------|---------------|----------|
| `from sc_neurocore.topology import TopologyAnalyzer, TopologyReport` | re-exports in `topology/__init__.py` | `tests/test_graph_topology*.py` |
| `TopologyReport.summary()` 4-line banner | direct method call | `test_summary` |
| `TopologyAnalyzer.analyze()` fills the whole report | direct method call | `tests/test_graph_topology_topology_analyzer.py` |

There is no integration with `sc_neurocore.network.Network` —
callers must extract the connectivity matrix manually from
projections (e.g. via `proj.indptr`, `proj.indices`, `proj.data`)
before constructing the analyser.

---

## 6. Known limits

### 6.1 Directed-graph metrics use undirected projection

`_clustering` and `_avg_path_length` symmetrise via
`np.maximum(adj, adj.T)` even when `directed=True`. The metrics
for genuinely directed graphs (weakly/strongly connected
components, directed clustering, in/out assortativity) are not
provided.

### 6.2 `hub_neurons` holds five nodes

`hub_neurons` holds the five nodes of the highest degree, or fewer if
N < 5. Where hubs span dozens of nodes, rank the degrees of the adjacency
matrix yourself.

### 6.3 Python loops

`_clustering` and `_bfs` are Python loops; from N ≈ 500 one `analyze()`
takes more than a second (§4). There is no Rust path.

---

## 7. Tests

```bash
PYTHONPATH=src python3 -m pytest tests/test_graph_topology_*.py -q
```

- `test_graph_topology_topology_analyzer.py` — a triangle, a chain, a
  disconnected graph, a complete graph, a random graph, a weight matrix as
  input and the summary text
- `test_graph_topology_path_sample_cap.py` — the default, an explicit and a
  disabled path-length cap
- `test_graph_topology_modularity.py` — the values listed in §3.4

Not covered: metrics of a genuinely directed input (§6.1) and the
sampling error of the path length above the cap.

---

## 8. References

- Watts D. J., Strogatz S. H. "Collective dynamics of small-world
  networks." *Nature* 393:440-442 (1998). The clustering
  coefficient definition used here.
- Humphries M. D., Gurney K. "Network 'small-world-ness': a
  quantitative method for determining canonical network
  equivalence." *PLoS ONE* 3(4):e0002051 (2008). The
  small-world sigma definition.
- Newman M. E. J. "Modularity and community structure in networks."
  *PNAS* 103(23):8577-8582 (2006). The modularity definition.
- Newman M. E. J. *Networks: An Introduction* (Oxford UP, 2010).
  General reference for assortativity, modularity, BFS path
  length.

Internal:

- Connectivity generators (the *other* topology module):
  [`api/network.md`](network.md) §6
- [Tutorial 83](../tutorials/83_topology.md)

---

## 9. Auto-rendered API

::: sc_neurocore.topology.analyzer
    options:
      show_root_heading: true
      show_source: true
      members:
        - TopologyAnalyzer
        - TopologyReport
