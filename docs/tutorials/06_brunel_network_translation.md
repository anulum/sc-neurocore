<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 06: Translate a Brian2 Network

Nicolas Brunel described in 2000 a random network of excitatory and inhibitory neurons that many simulators use as a
common test. This page takes the parameters of a Brian2 version and finds the parameters of the same network for a
neuron in floating point and for the neuron of the hardware. Both then run, and you see what the translation loses.

The programs are in the folder `benchmarks` of a source checkout; start Python in its root. The examples build on one
another; run them in order. Brian2 is not needed for them.

## 1. The network

`BrunelParams` holds the numbers. The defaults are those of a network of 1000 neurons; here it is smaller, so that a
loop in Python is fast enough:

```python
from benchmarks.brunel_translator import BrunelParams

network = BrunelParams(n_exc=100, n_inh=25)
print("inhibitory jump:", network.weight_inh, "mV")
```

```text
inhibitory jump: 0.5 mV
```

| Name | Value | Meaning |
|------|-------|---------|
| `tau_mem`, `dt` | 20 ms, 0.1 ms | time constant of the membrane, step |
| `v_threshold`, `v_reset`, `v_rest` | 20, 10, 0 mV | the neuron fires at the first and goes to the second |
| `weight_exc` | 0.1 mV | jump of the potential for each excitatory spike |
| `g_inh` | 5 | an inhibitory spike is so many times stronger |
| `conn_prob` | 0.1 | share of the pairs that are connected |

In Brian2 a spike changes the potential at once (`v_post += w`). `StochasticLIFNeuron.step(current)` multiplies its
argument by the resistance and by `dt` instead. So a synaptic jump must be added to `v` directly. Passed as a current
it would be ten times too small here.

Every neuron also receives random spikes from outside, at twice the rate that would just reach the threshold.
`benchmarks/snn_comparison.py` has the complete Brian2 model in `run_brian2_reference`.

## 2. Floating point

```python
import numpy as np
from sc_neurocore import StochasticLIFNeuron
from benchmarks.brunel_translator import translate_v1_stochastic_lif

outside = 2 * network.v_threshold / network.weight_exc * network.dt / network.tau_mem  # spikes per step


def rate(neurons, advance, excitatory, inhibitory, steps=1000):
    """Run the network and return the mean rate in spikes per second."""
    rng = np.random.default_rng(network.seed)
    count = len(neurons)
    weights = np.where(rng.random((count, count)) < network.conn_prob, excitatory, 0)
    weights[network.n_exc:] = np.where(weights[network.n_exc:] != 0, -inhibitory, 0)
    np.fill_diagonal(weights, 0)
    fired, total = np.zeros(count, dtype=bool), 0
    for _ in range(steps):
        jumps = weights[fired].sum(axis=0) + excitatory * rng.poisson(outside, count)
        fired = np.array([advance(neuron, jump) for neuron, jump in zip(neurons, jumps)], dtype=bool)
        total += fired.sum()
    return total / count / (steps * network.dt / 1000)


v1 = translate_v1_stochastic_lif(network)


def jump_then_leak(neuron, jump):
    neuron.v += jump
    return neuron.step(0.0)


neurons = [StochasticLIFNeuron(**v1["neuron_kwargs"]) for _ in range(network.n_total)]
print(f"{rate(neurons, jump_then_leak, v1['weight_exc'], v1['weight_inh']):.0f} spikes per second")
```

```text
108 spikes per second
```

## 3. The neuron of the hardware

`FixedPointLIFNeuron` computes with integers as `sc_lif_neuron.v` does. The translator multiplies each value by 256
and rounds it:

```python
from sc_neurocore import FixedPointLIFNeuron
from benchmarks.brunel_translator import translate_v3_fixed_point

v3 = translate_v3_fixed_point(network)
print("leak:", v3["leak_k"], "- time constant:", network.dt * 256 / v3["leak_k"], "ms instead of", network.tau_mem)
print("jumps:", v3["j_exc_q"] / 256, "and", v3["j_inh_q"] / 256, "mV")


def step_with_jump(neuron, jump):
    return neuron.step(leak_k=v3["leak_k"], gain_k=v3["gain_k"], I_t=int(jump))[0]


def fixed_point(**changes):
    return [
        FixedPointLIFNeuron(v_threshold=v3["v_threshold_q"], v_reset=v3["v_reset_q"], **changes)
        for _ in range(network.n_total)
    ]


for rest in (v3["refractory_period"], 2):
    neurons = fixed_point(refractory_period=rest)
    print(f"{rest} steps of rest: {rate(neurons, step_with_jump, v3['j_exc_q'], v3['j_inh_q']):.0f} spikes per second")
```

```text
leak: 1 - time constant: 25.6 ms instead of 20.0
jumps: 0.1015625 and 0.5 mV
0 steps of rest: 126 spikes per second
2 steps of rest: 73 spikes per second
```

Two things differ from section 2:

- **The leak.** `dt / tau_mem` is 1.28 of 256 and becomes 1. The membrane keeps its input longer, so the neurons fire
  more often.
- **The jumps.** 0.1 mV is 25.6 of 256 and becomes 26.

The third number shows what a rest after the spike does. The neurons of this network have none, so the translator
sets 0. Give the period yourself wherever you use this neuron: without it `FixedPointLIFNeuron` rests for 2 steps, while
the Verilog module `sc_lif_neuron` rests for none. During the rest it holds the resting potential, which is 0 mV and
not the reset of 10 mV, so it has to climb the whole way again.

`translate_v11_q16` does the same with 12 bits after the point in a word of 32 bits. Its leak is off by 2.3 % only.

## 4. Probabilities

`translate_v2_rate_matched` turns the numbers into probabilities for a `VectorizedSCLayer`, whose synapses are AND
gates:

```python
from benchmarks.brunel_translator import translate_v2_rate_matched

v2 = translate_v2_rate_matched(network)
print("weight:", v2["weight_prob"], "input:", v2["ext_prob"])
```

```text
weight: 0.005 input: 0.002
```

This is no translation of the network. The layer has neither a membrane nor a threshold nor negative weights, so it
gives the sums of the inputs and no spikes. A bitstream of 4096 bits holds about 20 ones for such a weight.

## 5. All variants

| Function | What it prepares |
|----------|------------------|
| `translate_v1_stochastic_lif` | the neuron in floating point |
| `translate_v7_noisy`, `_v8_refractory`, `_v9_post_kick`, `_v10_exact_leak` | the same with noise, with rest, with the jump after the step, with an exact leak |
| `translate_v12_stdp` | the same with synapses that learn |
| `translate_v15_jax`, `_v18_numba`, `_v19_pytorch_cuda`, `_v20_vectorized_numpy` | the same for JAX, Numba, a GPU and NumPy |
| `translate_v3_fixed_point`, `_v11_q16` | the neuron of the hardware |
| `translate_v4_hybrid`, `_v14_sobol`, `_v13_dot_product` | bitstream synapses in front of a neuron in floating point |
| `translate_v5_izhikevich`, `_v6_homeostatic` | other neuron models |
| `translate_v2_rate_matched`, `_v16_recurrent`, `_v17_memristive` | layers of probabilities without spiking neurons |

`benchmarks/snn_comparison.py` runs them, and Brian2 next to them when it is installed:

```bash
python benchmarks/snn_comparison.py --variant v1 --sim-ms 100
python benchmarks/snn_comparison.py --all --json results.json --markdown
python benchmarks/brian2_benchmark.py --scales 1000 --repeats 3
```

The first takes a minute or so. The second runs every variant with 1000 neurons for a second of the network and takes
much longer. [Comparison with Brian2](../benchmarks/comparison.md) gives the recorded times and rates, and says
where Brian2 is faster and where the rates differ.

Use Brian2 when you need synapses with conductances, dendrites or gap junctions. The programs here know jumps of
the potential only.

## Further reading

- [Tutorial 09: Compare the Python Model With the Hardware](09_hardware_cosimulation.md) checks the neuron of
  section 3 against its Verilog source.
- [Tutorial 31: Build and Run a Network](31_network_simulation_engine.md) builds networks from the parts of the
  library.
- N. Brunel: Dynamics of sparsely connected networks of excitatory and inhibitory spiking neurons. Journal of
  Computational Neuroscience 8, 183–208, 2000.
