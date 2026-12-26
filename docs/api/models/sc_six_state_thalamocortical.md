<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Reference page of SCSixStateThalamocorticalNeuron -->

# SCSixStateThalamocorticalNeuron

**Module:** `sc_neurocore.neurons.models.sc_six_state_thalamocortical`

**Source:** SC-NeuroCore project model. Releases before the correction of
[HillTononiNeuron](hill_tononi.md) published it under that name. Hill and Tononi (2005)
describe a different model, an integrate-and-fire cell with a moving threshold, so this
one claims no paper.

**Family:** conductance-based, six state variables

## Equations

$$\frac{dV}{dt} = -I_\text{Na} - I_\text{K} - I_h - I_T - I_\text{KNa} - I_L + I$$

| Current | Expression |
|---------|------------|
| Fast sodium | $g_\text{Na}\, m_\infty^3\, h_\text{Na}\, (V - E_\text{Na})$ |
| Delayed rectifier | $g_\text{K}\, n_\text{K}^4\, (V - E_\text{K})$ |
| Hyperpolarisation-activated | $g_h\, m_h\, (V - E_h)$ |
| Low-threshold calcium | $g_T\, m_{T,\infty}^2\, h_T\, (V - E_\text{Ca})$ |
| Sodium-dependent potassium | $g_\text{KNa}\, w\, (V - E_\text{K})$ |
| Leak | $g_L\, (V - E_L)$ |

The four gates $h_\text{Na}$, $n_\text{K}$, $m_h$ and $h_T$ follow
$dx/dt = (x_\infty - x)/\tau_x$. Every steady state is a logistic function
$1/(1 + e^{(V - V_{1/2})/k})$:

| Gate | $V_{1/2}$ (mV) | $k$ (mV) | Time constant (ms) |
|------|---------------:|---------:|--------------------|
| $m_\infty$ | -38 | -10 | instantaneous |
| $h_\text{Na}$ | -43 | 6 | $1 + 10/(1 + e^{(V+40)/10})$ |
| $n_\text{K}$ | -27 | -11.5 | $5 + 47\,e^{-((V+50)/25)^2}$ |
| $m_h$ | -75 | 5.5 | $20 + 1000/(e^{(V+71.5)/14.2} + e^{-(V+89)/11.6})$ |
| $m_{T,\infty}$ | -59 | -6.2 | instantaneous |
| $h_T$ | -83 | 4 | $30.8 + 211.4\,e^{(V+115.2)/5}/(1 + e^{(V+86)/3.2})$ below -81 mV, else 10 |

The sodium concentration $c$ (`na_i`) gates the sodium-dependent potassium current and is
removed by a saturating pump:

$$w = \frac{0.37}{1 + (38.7 / \max(c,\,0.01))^{3.5}}, \qquad
\frac{dc}{dt} = -0.001\, I_\text{Na} - P\,\frac{c}{c + K}$$

$P$ is `na_pump_max` and $K$ is `na_eq`. After each step $c$ is kept at or above 0.

`step(I)` advances all six variables by one classical fourth-order Runge–Kutta step of
`dt`. It returns 1 when $V$ crosses `v_threshold` upwards during the step. The crossing is
only observed; nothing is reset. `integrator="baseline_euler"` selects a forward Euler
step for comparisons with older results.

## Parameters

| Parameter | Default | Unit | Meaning |
|-----------|---------|------|---------|
| `v` | -65.0 | mV | Membrane potential at the start |
| `h_na`, `n_k`, `m_h`, `h_t` | 0.6, 0.3, 0.0, 0.9 | – | Gates at the start |
| `na_i` | 5.0 | mM | Sodium concentration at the start |
| `g_na`, `g_k` | 50.0, 5.0 | project scale | Fast sodium and delayed rectifier |
| `g_h`, `g_t` | 1.0, 3.0 | project scale | Hyperpolarisation-activated and low-threshold calcium |
| `g_kna`, `g_l` | 1.33, 0.02 | project scale | Sodium-dependent potassium and leak |
| `e_na`, `e_k`, `e_h`, `e_ca`, `e_l` | 50, -90, -43, 120, -70 | mV | Reversal potentials |
| `na_pump_max` | 20.0 | mM per unit of time | Largest pump rate |
| `na_eq` | 9.5 | mM | Concentration of half the pump rate |
| `dt` | 0.05 | ms | Time step |
| `v_threshold` | -20.0 | mV | Level whose upward crossing counts as an event |

`dt` and `na_eq` must be positive, conductances and the pump rate must not be negative,
and every value must be finite; anything else is refused with a `ValueError`. A step whose
result is not finite raises a `FloatingPointError` and leaves the state as it was.

## Measured behaviour

Constant current, 2000 ms, default parameters:

| Current | Events | Events in the second half |
|--------:|-------:|--------------------------:|
| -2 | 117 | 60 |
| 0 | 134 | 69 |
| 5 | 156 | 81 |
| 10 | 136 | 70 |
| 20 | 2 | 0 |

The cell is active without any input and fires in groups: at a current of 0 the first
events come at 0.2, 77.5, 80.6, 84.0 and 116.0 ms. A current of 20 holds it depolarised
and silences it.

## Example

```python
from sc_neurocore.neurons.models.sc_six_state_thalamocortical import (
    SCSixStateThalamocorticalNeuron,
)

neuron = SCSixStateThalamocorticalNeuron()
events = [neuron.step(0.0) for _ in range(40_000)]
print(sum(events))
# 134
```

## Backends

Python and Rust. Go and Julia sources of the same step are in `src/sc_neurocore/accel`.
The project has no hardware description of this model.

## Limits

The conductances are on a scale of the project and are not densities of a measured cell.
For the published thalamocortical model use [HillTononiNeuron](hill_tononi.md).
