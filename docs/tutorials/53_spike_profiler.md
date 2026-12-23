<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 53: Find Out Why a Spiking Network Does Not Learn

When a spiking network does not learn, the loss alone rarely says why. Often the spikes do: a layer
that never fires passes nothing on, and one that always fires says nothing. `SpikeProfiler` collects
the spikes, voltages and gradients of each layer and names what looks wrong.

The examples build on one another; run them in order.

## 1. A network to look at

Two layers of leaky neurons receive random spikes. A batch has 16 samples, so the spikes of a step
form a matrix of 16 rows:

```python
import numpy as np
from sc_neurocore.profiling import SpikeProfiler

def run(hidden_gain, output_gain, steps=200):
    """Drive two layers with random spikes and record every step."""
    rng = np.random.default_rng(0)
    to_hidden = hidden_gain * rng.random((40, 30))
    to_output = output_gain * rng.random((30, 10))
    v_hidden, v_output = np.zeros((16, 30)), np.zeros((16, 10))
    profiler = SpikeProfiler()
    for _ in range(steps):
        inputs = rng.random((16, 40)) < 0.1
        v_hidden = 0.9 * v_hidden + inputs @ to_hidden
        hidden = v_hidden > 1.0
        v_output = 0.9 * v_output + hidden @ to_output
        output = v_output > 1.0
        profiler.record_step("hidden", hidden, voltages=v_hidden)
        profiler.record_step("output", output, voltages=v_output)
        v_hidden, v_output = v_hidden * ~hidden, v_output * ~output
    return profiler.report()

print(run(hidden_gain=0.02, output_gain=0.1).summary())
```

```text
SpikeProfiler Report: 200 steps, 40 neurons, 0 total spikes

  hidden: 30n, rate=0.000, dead=30, sat=0, V=0.396+/-0.084
  output: 10n, rate=0.000, dead=10, sat=0, V=0.000+/-0.000

Pathologies detected: 5
  [critical] dead_neurons @ hidden: 30/30 neurons (100%) fire in less than 1.0% of the steps
    Fix: Lower firing threshold by ~20% or increase input current gain
  [critical] silent_network @ hidden: Layer produces almost no spikes (max rate < 0.001)
    Fix: Check input encoding, lower all thresholds, or verify input data is non-zero
  [critical] dead_neurons @ output: 10/10 neurons (100%) fire in less than 1.0% of the steps
    Fix: Lower firing threshold by ~20% or increase input current gain
  [critical] silent_network @ output: Layer produces almost no spikes (max rate < 0.001)
    Fix: Check input encoding, lower all thresholds, or verify input data is non-zero
  [warning] voltage_collapse @ output: Voltage std = 0.00e+00 — neurons not integrating input
    Fix: Increase input current or check connectivity
```

`rate` is the share of the steps in which a neuron fires, averaged over the samples. The weights
into the hidden layer are too small: its voltage stays far below the threshold of 1, so neither
layer fires. All that is said about the output layer has the same cause. Start with the first layer
that looks wrong; the ones after it often recover with it.

## 2. Change it and look again

Much larger weights make both layers fire, but now the output layer fires in almost every step. Its
spikes no longer depend on the input:

```python
report = run(hidden_gain=0.6, output_gain=2.0)
print(report.summary())
```

```text
SpikeProfiler Report: 200 steps, 40 neurons, 97209 total spikes

  hidden: 30n, rate=0.695, dead=0, sat=0, V=1.417+/-0.721
  output: 10n, rate=0.953, dead=0, sat=9, V=20.680+/-9.764

Pathologies detected: 1
  [warning] saturated_neurons @ output: 9/10 neurons (90%) fire almost every step
    Fix: Raise threshold or reduce input gain to restore sparse coding
```

With weights between the two both layers are in order:

```python
report = run(hidden_gain=0.2, output_gain=0.1)
print(report.summary())
print("critical:", report.has_critical)
```

```text
SpikeProfiler Report: 200 steps, 40 neurons, 38998 total spikes

  hidden: 30n, rate=0.302, dead=0, sat=0, V=0.782+/-0.379
  output: 10n, rate=0.314, dead=0, sat=0, V=0.756+/-0.459

No pathologies detected.
critical: False
```

## 3. What it looks for

| Name | Reported when | Severity |
|------|---------------|----------|
| `dead_neurons` | more than 10 % of the neurons have a rate below `dead_threshold` (0.01) | warning, critical above 50 % |
| `saturated_neurons` | more than 30 % of the neurons have a rate above `saturated_threshold` (0.95) | warning |
| `silent_network` | no neuron of a layer reaches a rate of 0.001 | critical |
| `voltage_collapse` | the voltages do not move at all | warning |
| `gradient_explosion` | one gradient is 100 times the mean of its layer, or the first layer has 100 times the gradient of the last | critical |
| `gradient_vanishing` | the first layer has less than 1/100 of the gradient of the last | critical |

The first two limits and the factor of `gradient_explosion` are arguments of `SpikeProfiler`. A rate
below 0.01 shows only after a few hundred steps, so record that many before you trust the finding.

## 4. Gradients

The gradient of a spike is replaced by a smooth function, which is small when the voltage is far
from the threshold. In a deep network these small factors multiply. This one has eight layers, and
the backward pass records what reaches each of them:

```python
rng = np.random.default_rng(1)
weights = [rng.normal(0, 0.5, (30, 30)) for _ in range(8)]

spikes, voltages = [(rng.random((16, 30)) < 0.3).astype(float)], []
for matrix in weights:
    voltages.append(spikes[-1] @ matrix)
    spikes.append((voltages[-1] > 1.0).astype(float))

gradient, reaching = np.ones((16, 30)), []
for matrix, voltage in zip(reversed(weights), reversed(voltages)):
    gradient = gradient / (1 + 10 * np.abs(voltage - 1.0)) ** 2
    reaching.insert(0, gradient)
    gradient = gradient @ matrix.T

profiler = SpikeProfiler()
for number in range(8):
    profiler.record_step(f"layer {number + 1}", spikes[number + 1], gradients=reaching[number])
report = profiler.report()
for finding in report.pathologies:
    if finding.category == "gradient_vanishing":
        print(finding.message)
        print(finding.suggestion)
```

```text
The first layer receives 6.4e-05 of the gradient of the last layer
Add skip connections, use adaptive surrogate gradient slope, or reduce network depth
```

Record the layers in the order from the input to the output, as here: the profiler compares the first
and the last one. The norm of each layer stands in the report:

```python
for name, stats in report.layer_stats.items():
    print(f"{name}  {stats.gradient_norm_mean:.1e}")
```

```text
layer 1  1.3e-04
layer 2  1.6e-03
layer 3  1.3e-02
layer 4  2.1e-02
layer 5  7.8e-02
layer 6  1.4e-01
layer 7  9.5e-01
layer 8  2.1e+00
```

## 5. In your training

Create one profiler, call `record_step` for each layer in every step, and read the report after each
epoch. Call `profiler.reset()` afterwards, or the next report still contains the old epochs. For
PyTorch pass `tensor.detach().cpu().numpy()`.

The findings are rules of thumb. A layer may be silent because the task needs no more, and a network
without a finding can still fail to learn.

## Further reading

- [Spike Profiler](../api/spike_profiler.md) lists the fields of the report.
- F. Zenke, T. P. Vogels: The remarkable robustness of surrogate gradient learning. Neural
  Computation 33(4), 899-925, 2021.
