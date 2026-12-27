<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 47: Fit a Neuron Model to a Recording

`fit` takes a recorded voltage and the current that was injected, tries several neuron models and
returns the ones whose voltage comes closest, with their parameters. This tutorial fits recordings
whose true parameters are known, because they come from a model. That shows what a fit can find, and
what it cannot.

The examples build on one another; run them in order.

## 1. A recording below the threshold

A cell receives a weak current step. It charges and discharges, but does not spike:

```python
import numpy as np
from sc_neurocore.neurons.models import Izhikevich2007Neuron

def record(neuron, current):
    """Voltage of a neuron after every time step."""
    voltage = []
    for value in current:
        neuron.step(float(value))
        voltage.append(neuron.v)
    return np.array(voltage)

DT = 0.5  # ms
weak = np.zeros(120)
weak[10:80] = 60.0  # pA
cell = Izhikevich2007Neuron(C=80.0, k=0.8, dt=DT)
quiet = record(cell, weak)
print(f"{quiet.min():.1f} to {quiet.max():.1f} mV")
```

```text
-60.0 to -54.6 mV
```

A recording from an experiment takes the place of `quiet`: two arrays of the same length, voltage in
mV and current in the unit that the model uses.

## 2. Fit it

`candidates` names the models to try. Without it, `fit` compares ten models, which takes a while for
a long recording: `AdExNeuron`, `AlphaNeuron`, `ExpIFNeuron`, `FitzHughNagumoNeuron`,
`HodgkinHuxleyNeuron`, `Izhikevich2007Neuron`, `LapicqueNeuron`, `MorrisLecarNeuron`,
`QuadraticIFNeuron` and `StochasticLIFNeuron`. `dt` is the time step of the recording:

```python
from sc_neurocore.autofit import fit

results = fit(quiet, weak, dt=DT, candidates=["Izhikevich2007Neuron", "ExpIFNeuron"])
for result in results:
    print(f"{result.model_name:22} rms error {result.rmse:.1f} mV")
```

```text
Izhikevich2007Neuron   rms error 0.0 mV
ExpIFNeuron            rms error 1.9 mV
```

The best model comes first. Its parameters stand in `params`; the true ones were 80 for the
capacitance `C` and 0.8 for `k`:

```python
best = results[0]
print({name: round(best.params[name], 2) for name in ("C", "k", "vr", "vt")})
```

```text
{'C': 80.0, 'k': 0.8, 'vr': -60.0, 'vt': -40.0}
```

The fit found them. The other parameters it cannot know: `vpeak`, `c` and `d` act only when the cell
spikes, and this recording has no spike. Their values in `params` are arbitrary, although the error
is zero:

```python
changed = {**best.params, "vpeak": 30.0, "c": -50.0, "d": 100.0}
print(np.allclose(record(Izhikevich2007Neuron(**changed), weak), quiet, atol=0.01))
```

```text
True
```

So a small error says that the model can reproduce the recording. It does not say that every
parameter is right.

## 3. A recording with spikes

`extract_features` describes a spike train by a few numbers. A spike is a rise above `threshold`,
0 mV by default. Times are in the unit of `dt`, so the rate is in spikes per millisecond here:

```python
from sc_neurocore.autofit.features import extract_features

strong = np.zeros(120)
strong[10:110] = 300.0
spiking = record(Izhikevich2007Neuron(C=80.0, k=0.8, dt=DT), strong)
features = extract_features(spiking, dt=DT)
print(f"{features['spike_count']} spikes, one every {features['mean_isi']:.1f} ms, "
      f"rate {1000 * features['firing_rate']:.0f} Hz")
```

```text
4 spikes, one every 13.3 ms, rate 67 Hz
```

A fit to spikes is much harder. A spike that comes a few milliseconds too early costs as much as a
missing one, so the error has many local minima, and the search starts from the default parameters
of the model. Here it ends in one of these minima, although the model is the one that made the
recording:

```python
found = fit(spiking, strong, dt=DT, candidates=["Izhikevich2007Neuron"])[0]
print(found.rmse > 1.0)
```

```text
True
```

Compare `found.simulated_voltage` with the recording before you use such a result, and
`found.model_features` with `found.target_features`.

## 4. What the score means

The results are sorted by `combined_score`. One half is the rms error divided by the standard
deviation of the recording. The other half compares spike count, mean interval and resting voltage.
Zero is a perfect match.

- **Search range.** Each parameter may move between a quarter and four times its default. A cell
  outside this range is not found.
- **Spikes of integrate-and-fire models.** Many of these models reset at their threshold and never
  reach 0 mV. For them set `threshold` to a voltage just below the reset, or no spike is counted.
- **Models left out.** A model that cannot follow the current is missing in the results, and so is
  one without a voltage, such as `ThetaNeuron`, whose state is a phase. A misspelt name is left out
  too. A warning gives the name and the reason each time.

## 5. Use the fitted model

The parameters go straight into the class of the model:

```python
model = best.model_class(**best.params)
print(type(model).__name__, np.allclose(record(model, weak), best.simulated_voltage))
```

```text
Izhikevich2007Neuron True
```

To put the neuron on an FPGA, continue with [Tutorial 13](13_fixed_point_design.md) for the number
format and [Tutorial 14](14_network_export_deployment.md) for the export.

## Further reading

- C. Rossant et al.: Fitting neuron models to spike trains. Frontiers in Neuroscience 5, 9, 2011.
- C. Pospischil et al.: Minimal Hodgkin-Huxley type models for different classes of cortical and
  thalamic neurons. Biological Cybernetics 99(4), 427-441, 2008.
