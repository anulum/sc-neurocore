<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 57: Vary Spike Rasters During Training

A network trained on few recordings learns their accidents: the exact time of a spike, one missing
event, one noisy channel. Random changes hide the accidents. This tutorial changes rasters in ways
that recordings differ from each other, and makes the changes stronger from epoch to epoch.

A raster is a matrix of zeros and ones, one row for each time step and one column for each neuron.
The examples build on one another; run them in order.

## 1. One change at a time

`SpikeAugment` has six kinds of change. All are off until you set them:

```python
import numpy as np
from sc_neurocore.augmentation import SpikeAugment

spikes = (np.random.default_rng(0).random((100, 64)) < 0.1).astype(np.int8)
print(f"{spikes.sum()} spikes")

for name, augment in {
    "moved by up to 2 steps": SpikeAugment(jitter_steps=2),
    "10 % dropped": SpikeAugment(dropout_rate=0.1),
    "half as many again": SpikeAugment(rate_scale=(1.5, 1.5)),
    "1 % noise": SpikeAugment(bg_noise_rate=0.01),
    "5 % of the neurons stuck": SpikeAugment(hot_pixel_prob=0.05),
    "halves swapped": SpikeAugment(polarity_flip_prob=1.0),
}.items():
    changed = augment(spikes)
    print(f"{name:25}{changed.sum():5} spikes, {np.mean(changed != spikes):4.1%} of the raster differs")
```

```text
675 spikes
moved by up to 2 steps     648 spikes, 15.7% of the raster differs
10 % dropped               607 spikes, 1.1% of the raster differs
half as many again        1016 spikes, 5.3% of the raster differs
1 % noise                  724 spikes, 0.8% of the raster differs
5 % of the neurons stuck  1040 spikes, 5.7% of the raster differs
halves swapped             675 spikes, 18.8% of the raster differs
```

- Two spikes that move into the same step become one, so moving loses a few.
- `rate_scale` takes a lowest and a highest factor and draws one between them for each raster.
  Neurons keep their rates relative to each other, and a silent neuron stays silent.
- Swapping the halves makes sense for an event camera whose first half of the columns holds one
  polarity and whose second half holds the other. For other data leave it off.

## 2. A new variant every time

An object goes on drawing from its random stream, so each call gives another variant. That is what
a training needs. A new object with the same `seed` repeats the variants in the same order:

```python
augment = SpikeAugment(jitter_steps=2, dropout_rate=0.1, bg_noise_rate=0.01, seed=1)
first, second = augment(spikes), augment(spikes)
print("two calls equal:", np.array_equal(first, second))
print("repeated by a new object:", np.array_equal(
    SpikeAugment(jitter_steps=2, dropout_rate=0.1, bg_noise_rate=0.01, seed=1)(spikes), first
))
```

```text
two calls equal: False
repeated by a new object: True
```

Change the training data only. A test on changed rasters measures something else.

## 3. From easy to hard

`SpikeCurriculum` changes the rasters with the number of the epoch: short ones with many spikes at
the start, full ones with noise later. The values move along a straight line during the first part
of the training, `warmup_fraction`:

```python
from sc_neurocore.augmentation import SpikeCurriculum

curriculum = SpikeCurriculum(
    total_epochs=100,
    start_timesteps=20, end_timesteps=100,
    start_rate_scale=2.0, end_rate_scale=1.0,
    start_noise=0.0, end_noise=0.05,
    warmup_fraction=0.3,
)
for epoch in (0, 10, 20, 30, 99):
    shown = curriculum.apply_to_spikes(spikes, epoch, seed=epoch)
    print(f"epoch {epoch:2}: {len(shown):3} steps, {shown.mean():.1%} spikes "
          f"(factor {curriculum.rate_scale(epoch):.2f}, noise {curriculum.noise_rate(epoch):.3f})")
```

```text
epoch  0:  20 steps, 19.5% spikes (factor 2.00, noise 0.000)
epoch 10:  46 steps, 19.7% spikes (factor 1.67, noise 0.017)
epoch 20:  73 steps, 16.3% spikes (factor 1.33, noise 0.033)
epoch 30: 100 steps, 14.7% spikes (factor 1.00, noise 0.050)
epoch 99: 100 steps, 14.8% spikes (factor 1.00, noise 0.050)
```

The recording has 10 % spikes. At the start they are doubled. At the end the factor is 1, and what
exceeds 10 % is noise. Unlike `SpikeAugment`, this method draws from the `seed` of the call: give
every sample of every epoch its own number, or all of them get their noise in the same places.

A recording shorter than the scheduled length is filled up with silence, a longer one is cut at the
end. Set `end_timesteps` to the length of your recordings.

## 4. In a training

Both fit into one line where the batch is made:

```python
rasters = np.stack([spikes, np.roll(spikes, 5, axis=0), np.roll(spikes, 9, axis=1)])
augment = SpikeAugment(jitter_steps=1, dropout_rate=0.1)
for epoch in range(2):
    batch = np.stack([
        curriculum.apply_to_spikes(augment(raster), epoch, seed=1000 * epoch + number)
        for number, raster in enumerate(rasters)
    ])
    print(epoch, batch.shape)
```

```text
0 (3, 20, 64)
1 (3, 22, 64)
```

Whether the changes help depends on the data and on their strength. Train once with and once
without them, with several seeds each, and compare the accuracy on unchanged test data.

## Further reading

- [Augmentation](../api/augmentation.md) lists the parameters.
- Y. Li et al.: Neuromorphic data augmentation for training spiking neural networks. ECCV 2022.
- Y. Bengio et al.: Curriculum learning. ICML 2009.
