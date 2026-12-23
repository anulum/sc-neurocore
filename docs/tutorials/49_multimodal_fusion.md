<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 49: Join the Spikes of Several Sensors

A camera, a microphone and a motion sensor on one robot record with different time steps and
different numbers of channels. A network needs one matrix with one time axis. `MultiModalFusion`
builds it. This tutorial joins three recordings of one event and feeds the result to a layer.

The examples build on one another; run them in order.

## 1. Three recordings of one event

Something falls to the floor 60 ms after the start. Each sensor records 100 ms with its own time
step, and a row of its matrix is one step:

```python
import numpy as np

EVENT_MS, LENGTH_MS = 60, 100

def recording(channels, step_ms, active):
    """Spikes of the first `active` channels at the time of the event."""
    spikes = np.zeros((int(LENGTH_MS / step_ms), channels))
    spikes[int(EVENT_MS / step_ms), :active] = 1
    return spikes

trains = {
    "camera": recording(channels=128, step_ms=1, active=40),
    "microphone": recording(channels=32, step_ms=0.5, active=12),
    "motion": recording(channels=6, step_ms=10, active=3),
}
for name, spikes in trains.items():
    print(f"{name:10} {spikes.shape}, spikes in row {np.flatnonzero(spikes.any(axis=1))}")
```

```text
camera     (100, 128), spikes in row [60]
microphone (200, 32), spikes in row [120]
motion     (10, 6), spikes in row [6]
```

## 2. Join them

`ModalityConfig` names each sensor, its channels and its time step in microseconds. The output has a
step of its own, here 10 ms:

```python
from sc_neurocore.fusion import ModalityConfig, MultiModalFusion

sensors = [
    ModalityConfig("camera", n_channels=128, dt_us=1000),
    ModalityConfig("microphone", n_channels=32, dt_us=500),
    ModalityConfig("motion", n_channels=6, dt_us=10_000),
]
fuser = MultiModalFusion(sensors, output_dt_us=10_000)
fused = fuser.fuse(trains, duration_us=100_000)
print(fused.shape, "spikes in row", np.flatnonzero(fused.any(axis=1)))
```

```text
(10, 166) spikes in row [6]
```

The channels stand side by side, camera first, and the event is in one row for all sensors. These
rules hold for the time axis:

- A spike goes into the output step in which its own step ends.
- Several steps of a fast sensor in one output step give their largest value, so two spikes in one
  output step count as one.
- One step of a slow sensor gives one spike, not one in every output step that it covers.
- A recording shorter than the duration is followed by silence. A longer one is cut.
- A sensor that is missing in the dictionary stays silent.

The values of each sensor are divided by their maximum. Spike counts therefore end between 0 and 1.

## 3. Choose the output step

A long output step hides the order of events, a short one makes more rows. With 1 ms the slow motion
sensor answers later than the others, because its step of 10 ms ends 10 ms after the event began:

```python
fine = MultiModalFusion(sensors, output_dt_us=1000).fuse(trains, duration_us=100_000)
for name, columns in {"camera": slice(0, 128), "motion": slice(160, 166)}.items():
    print(name, np.flatnonzero(fine[:, columns].any(axis=1)))
```

```text
camera [60]
motion [69]
```

Sensors also have a delay of their own that the fusion does not know. Remove the rows of the delay
from the start of a recording before you join it.

## 4. The other modes

`sum` adds the first channel of all sensors, the second, and so on, and limits the sum to 1. It makes
sense only when channels of the same number mean the same thing. The output is as wide as the widest
sensor:

```python
summed = MultiModalFusion(sensors, output_dt_us=10_000, mode="sum").fuse(trains, 100_000)
print(summed.shape, "largest value", summed.max())
```

```text
(10, 128) largest value 1.0
```

`attention` keeps the channels side by side and multiplies each sensor by a weight. The weights are
equal at the start, and nothing learns them for you. Set them, for example to trust the camera less
in the dark:

```python
weighted = MultiModalFusion(sensors, output_dt_us=10_000, mode="attention")
weighted.attention_weights = np.array([0.2, 0.5, 0.3])
row = weighted.fuse(trains, duration_us=100_000)[6]
print("camera", row[0], "microphone", row[128], "motion", row[160])
```

```text
camera 0.2 microphone 0.5 motion 0.3
```

## 5. Feed a layer

`VectorizedSCLayer` takes probabilities between 0 and 1, which is what the fusion returns. Each row
is the input of one time step:

```python
from sc_neurocore import VectorizedSCLayer

layer = VectorizedSCLayer(n_inputs=fuser.n_output, n_neurons=4, length=256, seed=1)
activity = np.array([layer.forward(row) for row in fused])
print("silent rows:", activity[:6].max(), " row of the event:", activity[6].min() > 5)
```

```text
silent rows: 0.0  row of the event: True
```

## Further reading

- [Fusion](../api/fusion.md) lists the parameters.
- [Tutorial 45: DVS Pipeline](45_dvs_pipeline.md) turns the events of a camera into frames.
- G. Gallego et al.: Event-based vision: a survey. IEEE Transactions on Pattern Analysis and Machine
  Intelligence 44(1), 154-180, 2022.
