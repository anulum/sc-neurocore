<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 12: Signals as Bitstreams and Spikes

This tutorial encodes a sampled signal as bitstreams, filters it with a multiplexer, and finds a
frequency in the spikes of a neuron. Each result is compared with ordinary arithmetic.

The examples build on one another; run them in order.

## 1. Encode a signal

Each sample between 0 and 1 becomes a stream whose share of ones is the value of the sample. Here
the signal is a sine of 1 kHz, sampled at 16 kHz, with some noise:

```python
import numpy as np
from sc_neurocore import BitstreamEncoder

rng = np.random.default_rng(0)
time = np.arange(160) / 16_000
clean = 0.5 + 0.3 * np.sin(2 * np.pi * 1000 * time)
signal = np.clip(clean + rng.normal(0, 0.05, time.size), 0, 1)

def encode(values, length):
    """One stream per sample."""
    encoder = BitstreamEncoder(length=length, seed=1)
    return np.array([encoder.encode(float(value)) for value in values])

def rms(difference):
    """Root mean square."""
    return np.sqrt(np.mean(np.square(difference)))

for length in (256, 4096):
    print(f"L={length}: rms error {rms(encode(signal, length).mean(axis=1) - signal):.3f}")
```

```text
L=256: rms error 0.027
L=4096: rms error 0.007
```

## 2. A filter made of a multiplexer

A filter whose coefficients are positive and add up to 1 is a weighted mean of the last samples.
A multiplexer that picks sample n - k with the probability h[k] computes it without a multiplier:

```python
from scipy.signal import lfilter

taps = np.array([0.1, 0.2, 0.4, 0.2, 0.1])

def stochastic_filter(streams):
    """Pick for each output bit one of the last samples with the probability of its tap."""
    samples, length = streams.shape
    output = np.zeros_like(streams)
    for n in range(len(taps) - 1, samples):
        chosen = rng.choice(len(taps), size=length, p=taps)
        output[n] = streams[n - chosen, np.arange(length)]
    return output

exact = lfilter(taps, 1.0, signal)
settled = slice(len(taps) - 1, None)
for length in (256, 4096):
    filtered = stochastic_filter(encode(signal, length)).mean(axis=1)
    print(f"L={length}: rms error {rms((filtered - exact)[settled]):.3f}")
```

```text
L=256: rms error 0.031
L=4096: rms error 0.007
```

The result is again a stream, so filters can follow one another. Every one adds noise of its own,
and a stream four times as long halves it. Coefficients with both signs need the bipolar encoding
of [Tutorial 19](19_sc_theory_deep_dive.md).

## 3. What the filter does

The noise of the samples shrinks, and the sine loses some of its amplitude, exactly as with the
ordinary filter:

```python
delayed = clean[settled.start - 2 : -2]
print(f"noise before: {rms(signal - clean):.3f}")
smooth = exact[settled]
gain = np.dot(smooth - 0.5, delayed - 0.5) / np.dot(delayed - 0.5, delayed - 0.5)
print(f"noise after: {rms(smooth - 0.5 - gain * (delayed - 0.5)):.3f}")
print(f"amplitude: {gain:.2f} of the input")
```

```text
noise before: 0.048
noise after: 0.026
amplitude: 0.94 of the input
```

## 4. A frequency in a spike train

A neuron that is driven by a slow signal fires more often near its maxima. The spectrum of its
spikes shows the frequency of the signal:

```python
from sc_neurocore import StochasticLIFNeuron

steps = np.arange(4000) / 1000
neuron = StochasticLIFNeuron()
spikes = np.array([neuron.step(0.1 + 0.08 * np.sin(2 * np.pi * 7 * t)) for t in steps])

spectrum = np.abs(np.fft.rfft(spikes - spikes.mean()))
frequencies = np.fft.rfftfreq(spikes.size, d=0.001)
below = frequencies < 30
print(f"{spikes.sum()} spikes in 4 s, strongest frequency below 30 Hz: "
      f"{frequencies[below][spectrum[below].argmax()]:.0f} Hz")
```

```text
280 spikes in 4 s, strongest frequency below 30 Hz: 7 Hz
```

The search stops at 30 Hz because the spectrum of a spike train also has peaks at the firing rate
and its multiples.

## 5. React to a change

Two running averages of different length differ only after a change. Their difference marks the
steps of a signal and stays at zero in between:

```python
levels = np.repeat([0.2, 0.8, 0.2, 0.8], 50)
fast = slow = levels[0]
marks = []
for n, value in enumerate(levels):
    fast += 0.5 * (value - fast)
    slow += 0.1 * (value - slow)
    if abs(fast - slow) > 0.25:
        marks.append(n)
starts = [n for n in marks if n - 1 not in marks]
print("changes at", np.flatnonzero(np.diff(levels)) + 1, "found at", starts)
```

```text
changes at [ 50 100 150] found at [51, 101, 151]
```

## 6. Costs in hardware

An AND gate or a multiplexer needs far less logic than a multiplier, but the result takes L clock
cycles, and every stream needs random numbers. Which of the two designs wins depends on the
precision and the sampling rate. Synthesise both for your device before you decide; this tutorial
names no resource or power figures, because it measures none.

## Further reading

- [Tutorial 01: Stochastic Computing Fundamentals](01_stochastic_computing_fundamentals.md)
- [Tutorial 09: Hardware Co-simulation](09_hardware_cosimulation.md)
- [Tutorial 13: Fixed-Point Arithmetic for Hardware](13_fixed_point_design.md)
