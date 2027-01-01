<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Stochastic Computing for Neuroscientists

A guide for computational neuroscientists familiar with Brian2, NEST,
or NEURON who want to understand how SC-NeuroCore's approach differs
and where it offers advantages.

## From rate coding to bitstream coding

In traditional SNN simulators, a neuron's output is a spike train —
a sequence of events at specific times. The firing *rate* is estimated
by averaging over time windows or trials.

SC-NeuroCore encodes values as **bitstreams**: sequences of 0s and 1s
where the *probability of a 1* represents the encoded value. A bitstream
with 70% ones encodes the value 0.7. This is mathematically equivalent
to rate coding, but with a critical hardware advantage: multiplication
becomes a single AND gate.

```text
Rate coding:   rate = (spike count) / (time window)
SC coding:     probability = (1-count in bitstream) / (bitstream length)

Both represent values in [0, 1]. The difference is operational:
- Rate coding requires counting spikes and dividing
- SC coding performs arithmetic directly on the bit sequences
```

## Neuron model correspondence

| SC-NeuroCore class | Neuroscience equivalent | Key difference |
|-------------------|------------------------|----------------|
| `StochasticLIFNeuron` | LIF in Brian2/NEST | State is a bitstream probability, not a voltage |
| `SCIzhikevichNeuron` | Izhikevich (2003) | Same equations, SC bitstream I/O |
| `FixedPointLIFNeuron` | Digital LIF (NeuroGrid) | Q8.8 fixed-point, bit-true to FPGA |
| `HomeostaticLIFNeuron` | Homeostatic plasticity | Threshold adapts to maintain target rate |

### The StochasticLIFNeuron in detail

Standard LIF:

```text
dV/dt = -(V - V_rest)/τ_m + I(t)/C_m
if V ≥ V_th: spike, V → V_reset
```

SC-NeuroCore LIF:

```text
V_prob = leak * V_prob + gain * I_prob
V_prob is a probability in [0, 1]
spike = (V_prob ≥ threshold_prob)
if spike: V_prob → 0
```

The SC neuron operates on probabilities rather than voltages. The
leak factor is a multiplication (AND gate in hardware), and integration
is a counter. The behaviour is functionally equivalent for rate-coded
signals — verified in benchmarks against Brian2 Brunel networks.

## Synapse model correspondence

| SC-NeuroCore | Neuroscience | Operation |
|-------------|-------------|-----------|
| `BitstreamSynapse` | Static synapse | AND gate (weight × input) |
| `StochasticSTDPSynapse` | STDP (Bi & Poo 1998) | Trace-based, operates on bitstream |
| `RewardModulatedSTDPSynapse` | R-STDP (Florian 2007) | Three-factor: timing + eligibility + reward |

### STDP implementation

Traditional STDP computes Δw from precise spike timing:

```text
Δw = A+ × exp(-|Δt|/τ+)  if pre before post
Δw = -A- × exp(-|Δt|/τ-)  if post before pre
```

SC-NeuroCore's `StochasticSTDPSynapse` uses a **trace-based**
approximation that operates on individual bitstream steps:

1. Maintain a pre-synaptic trace (shift register of last N pre bits)
2. On each step: if post=1 and any recent pre=1 → LTP
3. If pre=1 and no recent post=1 → LTD
4. Weight update magnitude scales with `learning_rate`

This is computationally cheaper (no exponential, no floating-point)
and maps to ~10 logic gates in hardware.

## Network-level comparison

### Brunel balanced network

The network of excitatory and inhibitory neurons with random connections of
Brunel (2000), simulated for one second with eight seeds in Brian2 and with the
NumPy network of SC-NeuroCore, in the asynchronous irregular regime:

| Neurons | Mean rate, Brian2 | Mean rate, SC-NeuroCore (NumPy) |
|---------|-------------------|---------------------------------|
| 1,000 | 98.6 Hz (std 1.0) | 100.1 Hz (std 2.3) |
| 5,000 | 61.8 Hz (std 2.6) | 61.6 Hz (std 2.5) |

The rates stand in `benchmarks/results/brunel_parity_rerun_2026-10-12.json`. Both
simulators computed in floating point; the bitstream network was not part of this
comparison, and only mean rates were compared. How long the two take is described in the
[FAQ](faq.md#do-i-need-the-rust-engine): the NumPy network was faster than Brian2 at
1,000 and 5,000 neurons and slower at 10,000. Nothing was measured on an FPGA.

*Corrected 2026-12-27:* until release 4.3.0 this section named a run with 12,500
neurons, a CV of the intervals, a correlation of 0.97 and a fourfold speed-up. No
record of that run exists.

### Where SC diverges from traditional simulators

1. **Precision**: SC has inherent stochastic noise (std ∝ 1/√L).
   For L=256 the standard deviation is at most 0.031, about 5 bits. Whether
   that is enough depends on the model; compare with a run in floating point.

2. **Temporal resolution**: Each "step" processes L bits. The effective
   time resolution is L × clock_period. At 100 MHz with L=256, one
   neural step takes 2.56 μs — adequate for ms-scale dynamics.

3. **Continuous variables**: SC naturally represents [0, 1]. Bipolar
   values require encoding tricks (offset binary or XNOR gates).

4. **Multi-compartment**: Not natively supported. SC excels at
   point-neuron models. For multi-compartment models, use a
   conventional simulator for the compartmental computation and
   SC for the network-level connectivity.

## Translating a Brian2 script

Given a Brian2 network:

```python
# Brian2
from brian2 import *
G = NeuronGroup(100, 'dv/dt = -v/tau + I/C : volt', threshold='v > 1*mV', reset='v = 0*mV')
S = Synapses(G, G, 'w : 1', on_pre='v += w * mV')
```

The same connectivity as a rate-coded SC-NeuroCore layer:

```python
# SC-NeuroCore
import numpy as np

from sc_neurocore import VectorizedSCLayer

input_rates = np.full(100, 0.3)
layer = VectorizedSCLayer(n_inputs=100, n_neurons=100, length=256)
# Weights encode synaptic strengths as probabilities [0, 1]
# Forward pass: input_rates → output_rates
output_rates = layer.forward(input_rates)
```

This layer solves no membrane equation: it multiplies rates by weights with
bitstreams, so it answers what the rates of the target neurons are and not when
they spike. For spike times use a `Population` with a `Projection` of
`sc_neurocore.network`, as [Tutorial 31](../tutorials/31_network_simulation_engine.md)
shows.

## When to use SC-NeuroCore vs Brian2/NEST

| Use case | Recommended tool |
|----------|-----------------|
| Detailed biophysics (HH, multi-compartment) | Brian2/NEURON |
| Large-scale network dynamics | SC-NeuroCore (Rust) or NEST |
| RTL co-simulation research | SC-NeuroCore (selected FPGA paths) |
| STDP / learning experiments | SC-NeuroCore (STDP is native) |
| FPGA-oriented design exploration | SC-NeuroCore (board validation required) |
| Population rate dynamics | SC-NeuroCore (VectorizedSCLayer) |
| Published benchmarks (for comparison) | Brian2/NEST (community standard) |

## Further reading

- Tutorial 02: Building Your First SNN
- Tutorial 06: Brunel Network Translation
- Tutorial 08: Online Learning with STDP
- [Tutorial 11: Networks of Several Populations](../tutorials/11_multi_scale_networks.md)
- Research: Neuromorphic Computing Primer
