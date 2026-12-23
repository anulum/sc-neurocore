# SNN Model Compression

Weight pruning, structural pruning, stochastic-aware pruning, and quantisation for FPGA cost reduction.

## Pruning

Three pruning strategies:

- `prune_weights` — Magnitude-based: zero out weights with |w| below threshold. Standard approach.
- `prune_neurons` — Structural: remove entire neurons with low firing rates, reducing layer width (not just sparsity).
- `prune_stochastic` — for weights that are the probability of a one in a bitstream. A stream that is nearly constant is replaced by the constant: a weight near 0 becomes 0, a weight near 1 becomes 1 with its sign. Weights stay when the constant would be wrong by `min_popcount_bits` ones or more, that is, when `min(p, 1-p) * bitstream_length` reaches this limit.

```python
import numpy as np

from sc_neurocore.compression import prune_stochastic

weights = [np.array([[0.002, 0.3, 0.998]])]
pruned, report = prune_stochastic(weights, bitstream_length=256, min_popcount_bits=1.0)
print(pruned[0], f"{report.pruned_params} zero, {report.constant_params} constant")
```

::: sc_neurocore.compression.pruning
    options:
      show_root_heading: true
      members:
        - prune_weights
        - prune_neurons
        - prune_stochastic
        - PruningReport

## Quantisation

::: sc_neurocore.compression.quantization
    options:
      show_root_heading: true
      members:
        - quantize_weights
        - quantize_delays
