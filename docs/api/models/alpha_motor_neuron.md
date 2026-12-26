<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Reference page of AlphaMotorNeuron -->

# AlphaMotorNeuron

**Module:** `engine/src/neurons/motor/alpha_motor_neuron.rs`
**Python:** `sc_neurocore.neurons.models.alpha_motor_neuron`
**Reference:** Powers & Binder, J. Neurophysiol. 86, 2001; Heckman & Enoka, Compr. Physiol. 2(4), 2012
**Family:** Hodgkin-Huxley variant, spinal motor neuron with PIC and AHP
**State variables:** `v` (membrane potential), `h` (Na+ inactivation), `n` (K+ activation), `m_pic` (PIC activation), `h_pic` (PIC inactivation), `ca` (free intracellular Ca2+), `ca_buf` (buffered Ca2+)

---

## Biological Context

Alpha motor neurons are the final common pathway from the central nervous system to skeletal muscle. Located in the ventral horn of the spinal cord, they innervate extrafusal muscle fibres to produce force. They are among the largest neurons in the nervous system (soma diameter 50-80 µm), with correspondingly lower input resistance and higher rheobase than cortical neurons.

Key electrophysiological features:

- Persistent inward current (PIC) from L-type Ca2+ channels enables plateau potentials — self-sustained firing after brief input, a mechanism for graded force control
- Ca2+-dependent afterhyperpolarisation (AHP) from SK channels limits firing rate and produces the characteristic linear f-I relationship
- Larger soma → higher membrane capacitance (C_m = 1.5 µF/cm²) → slower dynamics
- Slow and fast motor units have different AHP durations (50-150 ms)

The PIC amplifies a drive and the AHP limits it. The section "Findings" says how much of this the default parameters show.

---

## Equations

### Membrane potential

$$C_m \frac{dV}{dt} = -I_{Na} - I_K - I_{PIC} - I_{AHP} - I_L + I_{ext}$$

### Wang-Buzsaki Na+/K+ gating

$$I_{Na} = g_{Na} m_\infty^3 h (V - E_{Na}), \quad I_K = g_K n^4 (V - E_K)$$

Standard WB alpha/beta rates with kinetic scaling $\phi = 4.0$.

### Persistent inward current (L-type Ca2+)

$$m_{PIC,\infty} = \frac{1}{1 + \exp(-(V + 40)/5)}, \quad \tau_m = 50 \text{ ms}$$

$$h_{PIC,\infty} = \frac{1}{1 + \exp((V + 40)/8)}, \quad
\tau_h = 200 + \frac{100}{1 + ((V + 40)/10)^2} \text{ ms}$$

$$I_{PIC} = g_{PIC} \, m_{PIC} \, h_{PIC} \, (V - E_{Ca})$$

Activation and inactivation are both half complete at -40 mV. The slow activation (50 ms) integrates over the inter-spike interval, and the slower inactivation ends a plateau.

### Ca2+ entry and buffering

$$J = 0.001 \max(-I_{PIC},\, 0) + \begin{cases} 0.02 & V > -10 \text{ mV} \\ 0 & \text{otherwise} \end{cases}$$

$$\frac{d\,ca}{dt} = \beta J - \frac{ca}{\tau_{Ca}}, \quad
\frac{d\,ca_{buf}}{dt} = (1 - \beta) J - \frac{ca_{buf}}{5\,\tau_{Ca}}$$

$\beta$ is `buf_ratio`, the part of the entering Ca2+ that stays free. Both pools are kept at or above 0.

### Ca2+-dependent AHP (SK channels)

$$c = ca + 0.01\, ca_{buf}, \quad AHP_\infty = \frac{c^2}{c^2 + 0.25}$$

$$I_{AHP} = g_{AHP} \, AHP_\infty \, (V - E_K)$$

---

## Parameters

| Parameter | Default | Unit | Description |
|-----------|---------|------|-------------|
| `v` | -65.0 | mV | Membrane potential |
| `h` | 0.8 | — | Na+ inactivation |
| `n` | 0.1 | — | K+ activation |
| `m_pic` | 0.0 | — | PIC activation |
| `h_pic` | 1.0 | — | PIC inactivation |
| `ca` | 0.0 | µM | Free intracellular Ca2+ |
| `ca_buf` | 0.0 | µM | Buffered Ca2+ |
| `g_na` | 35.0 | mS/cm² | Na+ conductance |
| `g_k` | 9.0 | mS/cm² | Delayed-rectifier K+ |
| `g_pic` | 0.15 | mS/cm² | Persistent inward current |
| `g_ahp` | 3.0 | mS/cm² | Ca2+-dependent K+ (AHP) |
| `g_l` | 0.3 | mS/cm² | Leak (larger soma) |
| `e_na` | 55.0 | mV | Na+ reversal |
| `e_k` | -90.0 | mV | K+ reversal |
| `e_ca` | 120.0 | mV | Ca2+ reversal |
| `e_l` | -65.0 | mV | Leak reversal |
| `c_m` | 1.5 | µF/cm² | Membrane capacitance (large soma) |
| `phi` | 4.0 | — | Kinetic scaling |
| `tau_ca` | 150.0 | ms | Decay time constant of the free Ca2+; the buffered pool decays five times slower |
| `buf_ratio` | 0.003 | — | Part of the entering Ca2+ that stays free |
| `dt` | 0.01 | ms | Integration timestep |
| `v_threshold` | -20.0 | mV | Spike detection threshold |

Sub-stepping: 50 steps per call (0.5 ms real time per call).

---

## Pipeline Status

| Checklist | Status |
|-----------|--------|
| Rust implementation | `engine/src/neurons/motor/alpha_motor_neuron.rs` |
| PyO3 wrapper | `pyo3_neurons.rs` via `py_neuron_default!` |
| NetworkRunner wired | `NeuronVariant::AlphaMotor` |
| `create_neuron("AlphaMotor")` | Yes |
| `supported_models()` | Includes "AlphaMotor" |
| coverage tests | 11 (fire, no-fire, negative, AHP rate-limit, PIC, Ca2+, reset, bounded, NaN, extreme, performance) |
| Pipeline integration | Covered by `create_neuron_all_supported` |
| Benchmark | `alpha_motor_1k_steps`: **34.2 ms** (34.2 µs/step), i5-11600K |

---

## Benchmark (Criterion, i5-11600K @ 3.90 GHz)

| Benchmark | Median |
|-----------|-------:|
| alpha_motor_1k_steps | 34.2 ms |
| Per step | **34.2 µs** |

Slower than PV+ (4.35 ms/1k) due to higher C_m (1.5 vs 1.0), extra PIC and AHP current evaluations, and Ca2+ dynamics per sub-step. Measured 2026-04-04.

---

## Comparison with Related Models

| Property | Alpha Motor (this) | WangBuzsaki | PV+ FS | Izhikevich |
|----------|-------------------|-------------|--------|------------|
| PIC | Yes (L-type Ca2+) | No | No | No |
| AHP (Ca2+-dependent) | Yes (SK channels) | No | No | d param |
| C_m | 1.5 µF/cm² | 1.0 | 1.0 | — |
| Soma size | 50-80 µm | ~20 µm | ~20 µm | — |

---

## Findings

1. **AHP limits firing rate.** The effect is small with the default parameters: 194 spikes in 1000 ms at a current of 5, and 200 with `g_ahp=0`.
2. **PIC responds to depolarisation.** `m_pic` rises from 0 to 0.26 during 1000 ms at a current of 3 and raises the count from 69 spikes (`g_pic=0`) to 159. After 500 ms at a current of 8 the cell fires 11 more spikes without any input and then rests.
3. **Ca2+ accumulates during spiking.** After 1000 ms at a current of 5, `ca` is 0.003 and `ca_buf` is 4.05.
4. **Reset restores deterministic state.** Post-reset neuron matches fresh neuron bit-exactly.
5. **NaN-safe after reset.** In the engine model a NaN input corrupts the state, and reset() restores finite values. The Python class refuses such an input and keeps its state.
6. **Extreme input tolerant.** An input of ±1e6 does not make the engine model panic, and reset() restores a finite state.
