<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 45: From an Event Camera to Spikes

An event camera sends no pictures. Each pixel reports on its own when it becomes brighter (ON) or
darker (OFF), with a time in microseconds. This tutorial turns such events into spike trains and
frames, and lets two groups of spiking neurons tell in which direction a bar moves.

The examples build on one another; run them in order.

## 1. Events

An event has four values: the pixel `x` and `y`, the time `t` in microseconds, and the polarity `p`,
1 for ON and 0 for OFF. Here a bright bar, two pixels wide, crosses a sensor of 16 x 12 pixels and
moves by one pixel every 5 ms. Its front edge makes a column of ON events, its back edge a column of
OFF events, with a jitter of up to 1 ms:

```python
import numpy as np
from sc_neurocore.sensors import DVSLoader

WIDTH, HEIGHT = 16, 12

def moving_bar(direction, seed=0):
    """Events of a bar that moves to the right (1) or to the left (-1)."""
    rng = np.random.default_rng(seed)
    rows = []
    for step in range(WIDTH + 2):
        for column, polarity in ((step, 1), (step - 2, 0)):
            if 0 <= column < WIDTH:
                x = column if direction == 1 else WIDTH - 1 - column
                for y in range(HEIGHT):
                    rows.append((x, y, 5000 * step + rng.integers(0, 1000), polarity))
    return np.array(sorted(rows, key=lambda row: row[2]))

camera = DVSLoader(width=WIDTH, height=HEIGHT)
events = camera.from_numpy(moving_bar(1))
print(events.dtype.names, len(events), "events in", (events["t"].max() - events["t"].min()) // 1000, "ms")
```

```text
('x', 'y', 't', 'p') 384 events in 85 ms
```

`from_numpy` takes a plain array with the columns x, y, time and polarity, or a structured array
with these fields. A plain array may hold floats, but only whole numbers: a value that would change in
its integer field, such as a time in seconds, is refused.

## 2. Spike trains

`events_to_spike_trains` sorts the events into time bins. Every pixel gets two channels, one for ON
and one for OFF. A channel is 1 in a bin when at least one event fell into it:

```python
from sc_neurocore.sensors import events_to_spike_trains

spikes = events_to_spike_trains(events, WIDTH, HEIGHT, dt_us=1000)
print(spikes.shape, f"{spikes.mean():.1%} ones")

on = spikes[:, : WIDTH * HEIGHT].reshape(-1, HEIGHT, WIDTH)
for time in (0, 5, 10):
    print(f"{time:2d} ms, ON events in column", np.flatnonzero(on[time : time + 1].any(axis=(0, 1))))
```

```text
(87, 384) 1.1% ones
 0 ms, ON events in column [0]
 5 ms, ON events in column [1]
10 ms, ON events in column [2]
```

The first half of the channels is ON, the second OFF, row by row. Longer bins give fewer steps and
lose the exact time:

```python
for dt_us in (100, 1000, 10_000):
    trains = events_to_spike_trains(events, WIDTH, HEIGHT, dt_us=dt_us)
    print(f"{dt_us:6d} µs: {trains.shape[0]:4d} bins, {trains.sum()} spikes")
```

```text
   100 µs:  860 bins, 384 spikes
  1000 µs:   87 bins, 384 spikes
 10000 µs:   10 bins, 384 spikes
```

## 3. Frames

`events_to_frames` counts the events of each pixel instead. Its channel 0 is OFF and channel 1 ON:

```python
from sc_neurocore.sensors import events_to_frames

frames = events_to_frames(events, WIDTH, HEIGHT, dt_us=10_000)
print(frames.shape, frames.sum())
print("ON events for each column in the first frame:", frames[0, 1].sum(axis=0).astype(int))
```

```text
(10, 2, 12, 16) 384.0
ON events for each column in the first frame: [12 12  0  0  0  0  0  0  0  0  0  0  0  0  0  0]
```

## 4. Which way does it move

When the bar moves to the right, a pixel becomes brighter 5 ms after its left neighbour. A detector
for this direction compares each pixel with the past of the neighbour. One neuron for each column adds
up the matches of its rows and fires when most rows agree:

```python
from sc_neurocore import StochasticLIFNeuron

def spike_count(before, now):
    """Spikes of one neuron for each column that sees both events at once."""
    matches = (before & now).sum(axis=1) / HEIGHT
    neurons = [StochasticLIFNeuron(noise_std=0.0, refractory_period=0) for _ in range(matches.shape[1])]
    return sum(neuron.step(20.0 * drive) for row in matches for neuron, drive in zip(neurons, row))

def direction(events, delay=5):
    """Spikes of the detectors for right and left."""
    trains = events_to_spike_trains(camera.from_numpy(events), WIDTH, HEIGHT, dt_us=1000)
    on = trains[:, : WIDTH * HEIGHT].reshape(-1, HEIGHT, WIDTH)
    past, now = on[:-delay], on[delay:]
    return spike_count(past[:, :, :-1], now[:, :, 1:]), spike_count(past[:, :, 1:], now[:, :, :-1])

print("bar to the right:", direction(moving_bar(1)))
print("bar to the left: ", direction(moving_bar(-1)))
```

```text
bar to the right: (15, 0)
bar to the left:  (0, 15)
```

The delay sets the speed to which the detector answers. With another delay the two events no longer
meet:

```python
for delay in (3, 5, 10):
    print(f"delay {delay:2d} ms:", direction(moving_bar(1), delay=delay))
```

```text
delay  3 ms: (0, 0)
delay  5 ms: (15, 0)
delay 10 ms: (0, 0)
```

## 5. Events that do not fit

An event outside the given sensor is refused, because it would land in another pixel:

```python
try:
    events_to_spike_trains(events, width=8, height=12)
except ValueError as error:
    print(error)
```

```text
event 169 at x=8, y=0 lies outside the 8 x 12 sensor
```

`duration_us` limits the time from the first event on. Later events are left out, so recordings of
different length get the same shape:

```python
short = events_to_spike_trains(events, WIDTH, HEIGHT, dt_us=1000, duration_us=20_000)
print(short.shape, short.sum())
```

```text
(20, 384) 72
```

## Recordings from data sets

`DVSLoader().from_tonic("nmnist", index=0)` returns the events and the class of one recording. It
needs the package `tonic`, which downloads the data set into the folder `data` the first time. The
other name is `dvs_gesture`. N-MNIST has 34 x 34 pixels, DVS128 Gesture 128 x 128.

## Further reading

- [Sensors and DVS Pipeline](../api/sensors.md)
- [Tutorial 03: Surrogate Gradient Training](03_surrogate_gradient_training.md) trains networks on
  spike trains.
- P. Lichtsteiner, C. Posch, T. Delbruck: A 128 x 128 120 dB 15 µs latency asynchronous temporal
  contrast vision sensor. IEEE Journal of Solid-State Circuits 43(2), 566-576, 2008.
- G. Orchard et al.: Converting static image datasets to spiking neuromorphic datasets using
  saccades. Frontiers in Neuroscience 9, 437, 2015.
