# Transformers

SC-native transformer blocks built on stochastic attention.

- `StochasticTransformerBlock` — S-Former: spiking transformer with
  per-head stochastic attention over disjoint feature subspaces.
  Architecture: Input -> SC Multi-Head Attention -> scaled addition -> SC
  Dense FF -> scaled addition -> Output. A scaled addition gives the mean
  of its inputs, as a multiplexer does, so an input in [0, 1] gives an
  output in [0, 1] and blocks can follow each other. `d_model` must be divisible by
  `n_heads`; each head owns `d_model / n_heads` contiguous channels.
  Inputs must be finite one- or two-dimensional arrays with trailing
  dimension `d_model`.

*Correction, 26 December 2026.* In releases up to 4.3.0 the feed-forward part
limited its sums to 1. With eight channels every hidden value was at that limit,
so the output hardly depended on the input, and it lay near 8 instead of in
[0, 1]. The sums are divided by the number of their inputs now. There never was a
layer normalisation, which this page named before.

```python
import numpy as np
from sc_neurocore.transformers import StochasticTransformerBlock

block = StochasticTransformerBlock(d_model=64, n_heads=4, length=256)
input_sequence = np.random.default_rng(1).random((3, 64))
output = block.forward(input_sequence)
```

See [Tutorial 54: Spiking Transformers](../tutorials/54_spikformer.md).

::: sc_neurocore.transformers.block
    options:
      show_root_heading: true
