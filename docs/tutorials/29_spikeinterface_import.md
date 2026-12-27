<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 29: Use Recorded Spikes

This tutorial turns the spike times of a sorted recording into bitstreams, currents and probabilities for a
network. The adapter `sc_neurocore.adapters.spikeinterface` takes one list of times for each unit, and it reads
them from an object of the package [SpikeInterface](https://spikeinterface.readthedocs.io/), which opens the
files of most recording systems.

| Function | Gives | For |
|----------|-------|-----|
| `spike_trains_to_bitstreams` | a 0 or 1 for each unit and time bin | bitstream arithmetic |
| `spike_trains_to_population_input` | the same, turned round, as currents | the network engine |
| `firing_rates_to_sc_probs` | one probability for each unit | layers that take probabilities |
| `from_sorting` | bitstreams from a sorting of SpikeInterface | files |

The examples build on one another; run them in order. They do not need SpikeInterface.

## 1. Lists of spike times

The times are in milliseconds, and the keys are the numbers of the units:

```python
import numpy as np
from sc_neurocore.adapters.spikeinterface import (
    firing_rates_to_sc_probs,
    spike_trains_to_bitstreams,
    spike_trains_to_population_input,
)

spike_times = {
    0: np.array([10.0, 25.0, 40.0, 80.0, 120.0]),
    1: np.array([15.0, 50.0, 90.0]),
    2: np.array([5.0, 30.0, 60.0, 100.0, 140.0, 180.0]),
}
bitstreams = spike_trains_to_bitstreams(spike_times, duration_ms=200.0, dt=1.0)
currents = spike_trains_to_population_input(spike_times, duration_ms=200.0, dt=1.0)
probabilities = firing_rates_to_sc_probs(spike_times, duration_ms=200.0, max_rate_hz=50.0)
print("bitstreams:", bitstreams.shape, "with", bitstreams.sum(axis=1), "ones")
print("currents:", currents.shape)
print("probabilities:", probabilities)
```

```text
bitstreams: (3, 200) with [5 3 6] ones
currents: (200, 3)
probabilities: [0.5 0.3 0.6]
```

Look out for three things:

- Two spikes of a unit in the same bin become one. Choose `dt` no longer than the shortest interval.
- The functions read the time from 0 to `duration_ms`. Spikes before and after it are left out.
- `max_rate_hz` is the rate that becomes probability 1. Higher rates become 1 as well.

## 2. Into a layer

`VectorizedSCLayer` takes one probability for each input and multiplies it with its weights as bitstreams:

```python
from sc_neurocore import VectorizedSCLayer

weights = np.array([[0.6, 0.4, 0.8], [0.1, 0.9, 0.1]])  # 3 inputs, 2 neurons
layer = VectorizedSCLayer.from_exported_weights({"weight": weights}, length=4096, seed=1)
print("layer:", layer.forward(probabilities).round(1), "exact:", (weights @ probabilities).round(1))
```

```text
layer: [0.9 0.4] exact: [0.9 0.4]
```

## 3. Into a network

Each column of `currents` drives one neuron. A `TimedArray` with two dimensions gives every neuron of a population
its own column:

```python
from sc_neurocore.network import Network, Population, SpikeMonitor, TimedArray

cells = Population("SCLapicqueLIFNeuron", n=3)
stimulus = TimedArray(30.0 * currents)  # a spike of the recording lifts the potential over the threshold
stimulus.target = cells
monitor = SpikeMonitor(cells)
Network(cells, stimulus, monitor).run(duration=0.2, dt=0.001)
print("recorded:", bitstreams.sum(axis=1), "model:", [len(monitor.spike_trains.get(unit, [])) for unit in range(3)])
```

```text
recorded: [5 3 6] model: [5, 3, 6]
```

The step of the network has to be the bin of the recording, here 1 ms.

## 4. Compare model and recording

The functions of `sc_neurocore.analysis` take one value for each step. A second model gets a weaker current, so that
one spike is not enough:

```python
from sc_neurocore.analysis import cv_isi, firing_rate

weaker = Population("SCLapicqueLIFNeuron", n=3)
stimulus = TimedArray(15.0 * currents)
stimulus.target = weaker
monitor = SpikeMonitor(weaker)
Network(weaker, stimulus, monitor).run(duration=0.2, dt=0.001)

for unit in range(3):
    model = np.zeros(200, dtype=np.int8)
    model[monitor.spike_trains.get(unit, [])] = 1  # a silent unit has no entry
    print(f"unit {unit}: recorded {firing_rate(bitstreams[unit], dt=0.001):.0f} Hz with a variation of "
          f"{cv_isi(bitstreams[unit]):.2f}, model {firing_rate(model, dt=0.001):.0f} Hz")
```

```text
unit 0: recorded 25 Hz with a variation of 0.45, model 5 Hz
unit 1: recorded 15 Hz with a variation of 0.07, model 0 Hz
unit 2: recorded 30 Hz with a variation of 0.18, model 0 Hz
```

`sc_neurocore.analysis` is part of a source checkout and not of the installed package.

## 5. From files

`pip install spikeinterface` brings the readers. `from_sorting` asks the object that they return for the units, the
sampling frequency, the number of samples and the spikes of each unit. Any object with these four methods will do,
so you can write one for a format of your own:

```python
from sc_neurocore.adapters.spikeinterface import from_sorting


class MySorting:
    """Spikes as numbers of samples, at 30,000 samples per second."""

    spikes = {0: np.array([300, 750, 1200]), 1: np.array([450, 1500])}

    def get_unit_ids(self):
        return list(self.spikes)

    def get_sampling_frequency(self):
        return 30_000.0

    def get_total_samples(self):
        return 6000

    def get_unit_spike_train(self, unit):
        return self.spikes[unit]


matrix = from_sorting(MySorting(), dt=1.0)
print(matrix.shape, [np.flatnonzero(row).tolist() for row in matrix])
```

```text
(2, 200) [[10, 25, 40], [15, 50]]
```

A sorting of SpikeInterface must fulfil three conditions, which were checked with version 0.106.2:

- It knows its recording. Call `sorting.register_recording(recording)` first; without it the length is unknown and
  SpikeInterface refuses.
- It has one segment. `spikeinterface.select_segment_sorting(sorting, 0)` takes one out; register the recording of
  that segment afterwards.
- The names of its units are whole numbers. `sorting.rename_units([0, 1, 2])` gives others new names.

## Further reading

- [Interfaces](../api/interfaces.md) lists the functions.
- [Tutorial 23: Spike Train Analysis](23_spike_train_analysis.md) — 127 analysis functions
- [Tutorial 31: Build and Run a Network](31_network_simulation_engine.md) explains populations and monitors.
