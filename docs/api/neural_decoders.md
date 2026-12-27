# Neural Population Decoders

`sc_neurocore.analysis.spike_stats.neural_decoders` holds four small NumPy models. Each shares an
idea with a published model of neural population activity. **None of them is the model of its paper,
and none reaches the accuracy that a paper reports.** They are part of the source checkout and not of
the installed package.

`POYODecoder`, `POSSMDecoder` and `NDT3Decoder` have fixed random weights and no training. Their output
is a random feature map of the spikes. It says nothing about behaviour until a readout is fitted to
it, for instance a linear regression on part of a recording and a test on the rest. `CEBRAEncoder` is
trained on the data that you give it.

For the published models use the code of their authors.

## What is here and what is not

| Class | After | Here | Not here |
|-------|-------|------|----------|
| `POYODecoder` | Azabou et al. (2023) | One token per spike, one embedding per unit, cross-attention into and out of a small set of latents | Learnt weights, projections of queries, keys and values, self-attention between latents, rotary time codes, session embeddings, readout of behaviour |
| `POSSMDecoder` | Ryoo et al. (2025) | A recurrent state-space model that uses no later sample | Spike tokens and their cross-attention, readout of behaviour, session embeddings, learnt weights, pretraining |
| `NDT3Decoder` | Ye et al. (2025) | Counts in bins of 20 ms and attention that looks at no later bin | Learnt weights, pretraining, transformer layers, tokens of behaviour, phase and return, prediction of the next bin |
| `CEBRAEncoder` | Schneider et al. (2023) | Contrastive loss on normalised embeddings, positive pairs at a fixed distance in time, training | Pairs chosen by behaviour, negatives drawn from the recording, mini-batches, the networks of the paper |

## What the classes compute

### `POYODecoder`

A spike of unit `u` at time `t` is the vector `e = U[u] + PE(t)` with a random row `U[u]` and the
sinusoidal code `PE` of Vaswani et al. (2017). The latents are `softmax(L Eᵀ / √d) E` for random queries
`L`, where `E` holds the vectors of all spikes. `decode` reads them with the queries of the caller by
the same rule.

### `POSSMDecoder`

`h_t = Ā h_{t-1} + B̄ x_t` and `y_t = Re(C h_t) + D x_t`, where `x_t` is a fixed random projection of the
samples of all units at step `t`. The continuous model has `A_n = -1/2 + iπn`, the values that Gu et
al. (2022) call S4D-Lin; `B`, `C` and `D` are random. A step of length `dt` holds the input constant:
`Ā = exp(dt A)` and `B̄ = (Ā - 1) / A · B`. `step` keeps the state for the next call, and `reset` clears
it.

### `NDT3Decoder`

The counts `c_t` of all units in bin `t` give `e_t = W c_t + PE(t)`. The output of bin `t` is a weighted
mean of `e_s` over the bins `s ≤ t`, with the weights `softmax_s(e_t · e_s / √d)`, times a random matrix.
Despite its name `predict_next` predicts no bin.

### `CEBRAEncoder`

A network with one hidden layer, whose output is divided by its length, is trained by gradient descent
on the InfoNCE loss of van den Oord et al. (2018),

$$\mathcal{L} = -\frac{1}{N} \sum_i \log \frac{\exp(s_{ii} / \tau)}{\sum_j \exp(s_{ij} / \tau)},$$

where `s_ij` is the cosine similarity of sample `i` and the positive partner of sample `j`. In `fit` the
partner of a sample is the one `time_offset` samples later.

## Example

A recording of 20 units whose rates follow a slow angle. The encoder brings neighbouring samples
together, and the loss of its embedding falls below the value `ln N` of an embedding without any order.

```python
import numpy as np

from sc_neurocore.analysis.spike_stats import CEBRAEncoder, POYODecoder

rng = np.random.default_rng(0)
angle = 2.0 * np.pi * np.arange(200) / 50.0
preferred = 2.0 * np.pi * np.arange(20) / 20.0
counts = rng.poisson(4.0 * (1.0 + np.cos(angle[:, None] - preferred))).astype(float)

encoder = CEBRAEncoder(d_input=20, d_output=3, temperature=0.2, learning_rate=0.05, seed=1)
print(f"loss without order: {np.log(199):.2f}")
print(f"loss after training: {encoder.fit(counts, n_steps=300, time_offset=1):.1f}")
print("embedding:", encoder.transform(counts).shape)

trains = [(rng.random(500) < 0.02).astype(np.uint8) for _ in range(20)]
print("random features of a recording:", POYODecoder().encode(trains, dt=1.0).shape)
```

```text
loss without order: 5.29
loss after training: 3.7
embedding: (200, 3)
random features of a recording: (32, 64)
```

## Rust functions

`sc_neurocore_engine::analysis::neural_decoders` has functions for the spike tokens, the time code, the
attention, one step of the diagonal state-space model and the InfoNCE loss. The Python classes do not
call them.

## References

- M. Azabou et al., "A unified, scalable framework for neural population decoding", NeurIPS 2023,
  arXiv:2310.16046.
- A. H.-W. Ryoo et al., "Generalizable, real-time neural decoding with hybrid state-space models",
  NeurIPS 2025, arXiv:2506.05320.
- J. Ye et al., "A generalist intracortical motor decoder", bioRxiv (2025),
  doi:10.1101/2025.02.02.634313.
- S. Schneider, J. H. Lee and M. W. Mathis, "Learnable latent embeddings for joint behavioural and
  neural analysis", Nature 617 (2023) 360-368, doi:10.1038/s41586-023-06031-6.
- A. Vaswani et al., "Attention is all you need", NeurIPS 2017, arXiv:1706.03762.
- A. Gu et al., "On the parameterization and initialization of diagonal state space models",
  NeurIPS 2022, arXiv:2206.11893.
- A. van den Oord, Y. Li and O. Vinyals, "Representation learning with contrastive predictive coding",
  2018, arXiv:1807.03748.

## Reference

::: sc_neurocore.analysis.spike_stats.neural_decoders
    options:
      show_root_heading: true
