<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Reference page of StochasticLIFNeuron -->

# StochasticLIFNeuron

**Module:** `sc_neurocore.neurons.stochastic_lif`, also available as
`sc_neurocore.StochasticLIFNeuron`

**Source:** Gerstner and Kistler (2002), *Spiking Neuron Models*, Cambridge University
Press, [doi:10.1017/CBO9780511815706](https://doi.org/10.1017/CBO9780511815706)

**Family:** leaky integrate-and-fire, discrete time

## Equation

$$\frac{dv}{dt} = -\frac{v - v_\text{rest}}{\tau_\text{mem}} + R\,I + \sigma\,\xi(t)$$

`step(I)` advances it by one forward Euler step, and the noise by the Euler–Maruyama
rule:

$$v \leftarrow v - \frac{dt}{\tau_\text{mem}}(v - v_\text{rest}) + R\,I\,dt +
\sigma\sqrt{dt}\;\mathcal{N}(0, 1)$$

A potential that reaches the threshold ($v \geq v_\text{threshold}$) gives a spike and
goes to `v_reset`. For the next `refractory_period` steps the potential stays at `v_rest`
and the input is ignored.

The input term is not divided by $\tau_\text{mem}$. A constant current settles at
$v_\text{rest} + R\,I\,\tau_\text{mem}$, so with the default values it has to exceed
$1 / 20 = 0.05$ to make the neuron fire.

## Parameters

All potentials are normalised and have no unit.

| Parameter | Default | Unit | Meaning |
|-----------|---------|------|---------|
| `v_rest` | 0.0 | – | Resting potential |
| `v_reset` | 0.0 | – | Potential after a spike |
| `v_threshold` | 1.0 | – | Threshold |
| `tau_mem` | 20.0 | ms | Membrane time constant |
| `dt` | 1.0 | ms | Time step |
| `noise_std` | 0.0 | – | Noise scale $\sigma$; 0 makes the neuron deterministic |
| `resistance` | 1.0 | – | Factor $R$ of the input |
| `refractory_period` | 0 | steps | Steps without a spike after a spike |
| `seed` | `None` | – | Seed of the noise; the same seed repeats the same spikes |
| `entropy_source` | `None` | – | Object with `sample_normal(mean, std)` that replaces the generator |

A value outside its range and an input that is not finite are refused with a
`ValueError`.

## Measured behaviour

Constant current, 500 steps, default parameters:

| Current | Spikes | First spike at step |
|--------:|-------:|--------------------:|
| 0.05 | 0 | – |
| 0.051 | 6 | 76 |
| 0.06 | 14 | 34 |
| 0.1 | 35 | 13 |
| 0.5 | 166 | 2 |
| 1.0 | 500 | 0 |

From a current of 1.0 on, one step alone reaches the threshold, and the neuron fires at
every step. Below the threshold current, noise can still cause spikes: a current of 0.04
with `noise_std=0.05` and `seed=7` gives 37 spikes in 5000 steps.

## Bitstream input

`process_bitstream(bits, input_scale)` runs one step for each bit with the current
`bit * input_scale` and returns the spikes as `uint8`. It accepts a one-dimensional array
of zeros and ones only.

```python
import numpy as np

from sc_neurocore import StochasticLIFNeuron

neuron = StochasticLIFNeuron(tau_mem=20.0)
bits = np.array([1, 0, 1, 1, 0, 1, 0, 0], dtype=np.uint8)
print(neuron.process_bitstream(bits, input_scale=0.6).tolist())
# [0, 0, 1, 0, 0, 1, 0, 0]
```

## Backends

The class itself runs in Python. The hardware flow uses the schema `lif`, which belongs to
[LapicqueNeuron](lapicque.md).

## Limits

The potentials are normalised, so results are not in millivolts. The step is a forward
Euler step without an error estimate; choose `dt` well below `tau_mem`.
