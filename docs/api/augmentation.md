# Spike Augmentation

Data augmentation for spike rasters: temporal jitter, spike dropout, rate scaling, polarity flips,
background noise and hot pixels.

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
