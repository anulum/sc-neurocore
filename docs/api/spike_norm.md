# Spike Normalisation

Five batch normalisations for spiking networks, as forward computations in NumPy without gradients.

| Class | Mean and variance | Paper |
|-------|-------------------|-------|
| `ThresholdDependentBN` | of the batch; the output has the size of the threshold | Zheng et al., AAAI 2021 |
| `PerTimestepBN` | of each step | Kim and Panda, Frontiers in Neuroscience, 2021 |
| `TemporalEffectiveBN` | shared by all steps, with one factor for each step | Duan et al., NeurIPS 2022 |
| `MembranePotentialBN` | of the membrane potential | Guo et al., ICCV 2023 |
| `TemporalAccumulatedBN` | of all inputs up to the step | Jiang et al., ICLR 2024 |

In training `TemporalEffectiveBN` normalises a step with its own batch; the paper uses the samples of all steps.
`MembranePotentialBN.fused_threshold()` moves the normalisation into one threshold for each neuron, so that nothing
is left to compute after the training. `TemporalAccumulatedBN` counts the steps itself: call `reset()` before every
sample.

```python
from sc_neurocore.spike_norm import (
    ThresholdDependentBN, PerTimestepBN, TemporalEffectiveBN,
    MembranePotentialBN, TemporalAccumulatedBN,
)
```

See [Tutorial 75: Spike Normalization](../tutorials/75_spike_norm.md) for usage examples.

::: sc_neurocore.spike_norm.normalizers
    options:
      show_root_heading: true
      members:
        - ThresholdDependentBN
        - PerTimestepBN
        - TemporalEffectiveBN
        - MembranePotentialBN
        - TemporalAccumulatedBN
