# Spike Augmentation

Random changes of spike rasters: `SpikeAugment` moves, drops and adds spikes, and `SpikeCurriculum` makes the rasters of
a training longer and noisier from epoch to epoch. A raster has one row for each time step.

Every call of a `SpikeAugment` gives another variant; an object with the same seed repeats them in the same order.
`SpikeCurriculum.apply_to_spikes` draws from the seed of the call.

```python
import numpy as np
from sc_neurocore.augmentation import SpikeAugment

spikes = (np.random.default_rng(42).random((100, 64)) < 0.1).astype(np.int8)
augment = SpikeAugment(jitter_steps=1, dropout_rate=0.1, seed=42)
augmented = augment(spikes)
```

See [Tutorial 57: Spike Augmentation](../tutorials/57_spike_augmentation.md).

::: sc_neurocore.augmentation
    options:
      show_root_heading: true
