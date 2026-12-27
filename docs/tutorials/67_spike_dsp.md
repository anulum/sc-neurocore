<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 67: Filter Spike Trains and Find Their Rhythm

`sc_neurocore.spike_dsp` holds small tools for spike trains: two filters that take spikes and return
spikes, a spectrum of the firing rate, and two ways to look at several time scales. A spike train is an
array of zeros and ones with one row for each time step; a second axis holds several trains.

The examples build on one another; run them in order. This line prints a train:

```python
import numpy as np


def line(train):
    return "".join("|" if spike else "." for spike in train)
```

## 1. A filter with a fixed window

`SpikeFIR` adds the last spikes, each with the weight of its age, and fires when the sum reaches the
threshold. With two weights and a threshold that needs both it finds spikes at a chosen distance:

```python
from sc_neurocore.spike_dsp import SpikeFIR

spikes = (np.random.default_rng(5).random(60) < 0.3).astype(np.int8)
pair = SpikeFIR(coefficients=np.array([0.5, 0.0, 0.0, 0.5]), threshold=1.0)
print("in   ", line(spikes))
print("pairs", line(pair.filter(spikes)))
```

```text
in    ...||..||..|.......|.|.|..|..|.|..|...|...|....||.|......|..
pairs .......|...|..............|..|....|...............|.........
```

Every spike of the output stands where a spike has another one three steps before it. A lower threshold
of 0.5 would fire for either of them.

- The output is a decision, not a filtered value: how far the sum exceeds the threshold is lost.
- The time before the first step counts as silent.
- A weight may be negative. Then a spike of that age keeps the filter from firing.

## 2. A filter that leaks

`SpikeIIR` keeps a sum that loses the part `1 - decay` in each step, grows by `gain` with each spike and
returns to 0 when it fires:

```python
from sc_neurocore.spike_dsp import SpikeIIR

leaky = SpikeIIR(decay=0.8, threshold=1.0, gain=0.5)
bursts = np.zeros(60, dtype=np.int8)
bursts[[3, 12, 21]] = 1
bursts[30:36] = 1
bursts[45:55] = 1
print("in ", line(bursts))
print("out", line(leaky.filter(bursts)))
```

```text
in  ...|........|........|........||||||.........||||||||||.....
out ................................|..|...........|..|..|......
```

Single spikes disappear and bursts remain. Without the reset the sum would be a first-order low-pass
filter; with it the filter is a leaky integrate-and-fire neuron, and its output is not a linear function
of the input. The rate shows this too:

```python
rng = np.random.default_rng(0)
for rate in (0.05, 0.1, 0.2, 0.4, 0.8):
    train = (rng.random(20_000) < rate).astype(np.int8)
    print(f"{rate:4.0%} of the steps with a spike before, {leaky.filter(train).mean():5.1%} after")
```

```text
  5% of the steps with a spike before,  0.1% after
 10% of the steps with a spike before,  0.7% after
 20% of the steps with a spike before,  3.1% after
 40% of the steps with a spike before, 10.5% after
 80% of the steps with a spike before, 26.3% after
```

## 3. The rhythm of a train

`spike_fft` turns the train into a rate, the mean over the last `window_size` steps, and takes the Fourier
transform of it. Its sizes grow with the length of the recording.

Two trains fire at random, one with a rhythm of 8 Hz and one of 40 Hz:

```python
from sc_neurocore.spike_dsp import spike_fft

seconds = np.arange(4000) * 0.001
for rhythm in (8, 40):
    chance = 0.1 * (1 + np.sin(2 * np.pi * rhythm * seconds))
    train = (rng.random(4000) < chance).astype(np.int8)
    for window in (50, 5):
        frequencies, sizes = spike_fft(train, dt=0.001, window_size=window)
        found = frequencies[1:][sizes[1:].argmax()]  # the first entry is the mean rate
        print(f"rhythm of {rhythm} Hz, window of {window:2} steps: highest at {found:.2f} Hz")
```

```text
rhythm of 8 Hz, window of 50 steps: highest at 8.00 Hz
rhythm of 8 Hz, window of  5 steps: highest at 8.00 Hz
rhythm of 40 Hz, window of 50 steps: highest at 1.25 Hz
rhythm of 40 Hz, window of  5 steps: highest at 40.00 Hz
```

The window of 50 ms holds two whole periods of 40 Hz, and their mean is constant: the rhythm is gone
before the transform sees it. Take a window that is much shorter than the period you look for. The steps
between the frequencies are one divided by the length of the recording, here 0.25 Hz.

`spike_power_spectrum` returns the power spectral density, whose height does not depend on the length. A
window of one step leaves the train as it is. Spikes that do not depend on one another then have twice their
rate at every frequency, less the share of steps with a spike; here 2 × 50 Hz × 0.95 = 95 Hz:

```python
from sc_neurocore.spike_dsp import spike_power_spectrum

for steps in (10_000, 100_000):
    train = (rng.random(steps) < 0.05).astype(np.int8)
    frequencies, density = spike_power_spectrum(train, dt=0.001, window_size=1)
    print(f"{steps:7,} steps: mean density of {density[1:].mean():.0f} Hz")
```

```text
 10,000 steps: mean density of 95 Hz
100,000 steps: mean density of 93 Hz
```

## 4. Several time scales

`spike_haar_transform` divides a train into parts that add up to it. The first part compares each step with
the one before it, the second the last two steps with the two before them, then four with four and so on.
The last part is the mean that is left, here over 16 steps:

```python
from sc_neurocore.spike_dsp import spike_haar_transform

parts = spike_haar_transform(bursts, n_scales=4)
print("the sum is the train:", np.allclose(sum(parts), bursts))
for step in (21, 35, 54):
    print(f"step {step}:", " ".join(f"{part[step]:+.3f}" for part in parts))
```

```text
the sum is the train: True
step 21: +0.500 +0.250 +0.125 +0.000 +0.125
step 35: +0.000 +0.000 +0.250 +0.312 +0.438
step 54: +0.000 +0.000 +0.000 +0.375 +0.625
```

Step 21 holds a single spike, so the short parts are large. Step 35 ends a burst of six spikes and step 54
one of ten: there the long parts are. No value depends on a later step, so the transform can follow a train
while it is recorded.

`spike_wavelet_decompose` marks where a train is active. Scale 0 is the mean over 4 steps; each further
scale is the difference between the means over one window and over the double one. A step is marked when
the value exceeds half of its mean over the train:

```python
from sc_neurocore.spike_dsp import spike_wavelet_decompose

print("in     ", line(bursts))
for number, scale in enumerate(spike_wavelet_decompose(bursts, n_scales=4)):
    print("scale", number, line(scale))
```

```text
in      ...|........|........|........||||||.........||||||||||.....
scale 0 ...||||.....||||.....||||.....|||||||||......|||||||||||||..
scale 1 ......|||||.||||||||.||||||||.||||||.||||||..|||||||...|||||
scale 2 ...........|.......||.......||.|||||||||.||||||||||||||||.||
scale 3 ...................||.......||.||||||||||||||||||||.||||||||
```

The short scales mark each spike, the long ones the change between quiet and active stretches. In spite of
the name it is no wavelet transform: the marks are zeros and ones, and the train cannot be computed back
from them.

## 5. Many channels

All functions take an array of steps times channels and treat each channel by itself:

```python
channels = (rng.random((500, 64)) < 0.1).astype(np.int8)
smooth = SpikeFIR(coefficients=np.full(5, 0.2), threshold=0.4)  # two spikes within five steps
kept = smooth.filter(channels)
print(kept.shape, f"{channels.mean():.1%} -> {kept.mean():.1%}")
```

```text
(500, 64) 9.9% -> 7.8%
```

The filters run as loops in Python over the steps and the weights. They show what a circuit would do; for
long recordings with many channels use an array library.

The filters need no multiplier in hardware, because an input is 0 or 1 and a weight is either added or
not. The repository has no hardware module for them.

## Further reading

- [Spike DSP](../api/spike_dsp.md) lists the parameters.
- [Tutorial 23: Spike Train Analysis](23_spike_train_analysis.md) has measures of rate, regularity and synchrony.
- [Tutorial 70: Spike Codec](70_spike_codec.md) compresses spike trains.
