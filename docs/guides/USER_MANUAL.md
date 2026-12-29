<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — User manual
-->

# SC-NeuroCore User Manual

This manual leads through the library once, from a single number as a bitstream to generated hardware text.

**Reviewed for version 5.0.0.** Authors: Miroslav Šotek, Michal Reiprich.

`tests/test_docs_printed_examples.py` runs every Python example on this page and compares what it
prints with the output shown under it. `tests/test_docs_user_manual.py` fails when the version above is not
the version of the package, so every release asks for a review of this page.

## 1. What SC-NeuroCore is

SC-NeuroCore is a Python library for spiking neural networks and stochastic computing, with a path from a
model to hardware description text. It has four main parts:

- **Stochastic computing:** numbers as streams of random bits, and the gates that compute with them.
- **Neurons and networks:** a catalogue of neuron models, populations, projections, stimuli and monitors.
- **Hardware output:** fixed-point models and generators for Verilog, with co-simulation against the
  software model.
- **Studio:** a local application in the browser to build, run and analyse models.

Some parts are research code. The page [Supported workflows](supported_workflows.md) names what works with
the plain installation, and the [per-model evidence table](../api/model_fidelity_status.md) says for every
neuron model what has been checked. A model that this library offers is not thereby validated for medicine,
safety or any other regulated use.

## 2. Installation

SC-NeuroCore needs Python 3.14 or 3.15.

```bash
pip install sc-neurocore
sc-neurocore info
```

The second command prints the versions of the package and its optional parts, and which acceleration
lanes this computer has. Optional areas are installed as extras:

| Extra | What it adds |
| --- | --- |
| `sc-neurocore[studio]` | The Studio application |
| `sc-neurocore[training]` | Training with surrogate gradients in PyTorch |
| `sc-neurocore[nir]` | Import and export of the Neuromorphic Intermediate Representation |
| `sc-neurocore[sonata]` | Import of SONATA circuits |
| `sc-neurocore[accel]` | Numba for some kernels |
| `sc-neurocore[mpi]` | Networks that are distributed over several processes |

The [install profiles](install_profiles.md) describe all extras, and the
[optional dependency matrix](optional_dependency_matrix.md) shows which import each one enables. A few
packages, such as `analysis`, `viz` and `drivers`, are only in a source checkout and not in the wheel. This
manual says so where it uses one.

## 3. Numbers as bitstreams

A stochastic bitstream represents a number between 0 and 1 by the share of ones among its bits. The order
of the bits carries no meaning:

```python
from sc_neurocore import BitstreamEncoder, bitstream_to_probability

encoder = BitstreamEncoder(length=1024, seed=42)
bits = encoder.encode(0.7)
print(bits[:12], f"{bitstream_to_probability(bits):.3f}")
```

```text
[0 1 0 1 1 0 0 0 1 1 1 0] 0.696
```

A single stream misses the number by chance. The typical error falls with the square root of the length, so
four times as many bits halve it:

```python
import numpy as np
from sc_neurocore import BitstreamEncoder, bitstream_to_probability

for length in (256, 1024, 4096):
    errors = [
        bitstream_to_probability(BitstreamEncoder(length=length, seed=seed).encode(0.7)) - 0.7
        for seed in range(200)
    ]
    print(f"{length:4d} bits: typical error {np.sqrt(np.mean(np.square(errors))):.3f}")
```

```text
 256 bits: typical error 0.027
1024 bits: typical error 0.014
4096 bits: typical error 0.007
```

A Sobol sequence distributes the ones evenly and needs a shorter stream for the same precision:

```python
from sc_neurocore import bitstream_to_probability, generate_sobol_bitstream

print(f"{bitstream_to_probability(generate_sobol_bitstream(0.7, 256, seed=42)):.4f}")
```

```text
0.6992
```

### Computing with gates

An AND gate multiplies two streams, and a multiplexer that a third stream switches adds them, scaled by
one half. Both need streams that are independent of each other:

```python
import numpy as np
from sc_neurocore import RNG, bitstream_to_probability, generate_bernoulli_bitstream

a = generate_bernoulli_bitstream(0.2, 65536, rng=RNG(1))
b = generate_bernoulli_bitstream(0.6, 65536, rng=RNG(2))
switch = generate_bernoulli_bitstream(0.5, 65536, rng=RNG(3))
print(f"a * b       = {bitstream_to_probability(a & b):.3f}  (exact 0.120)")
print(f"(a + b) / 2 = {bitstream_to_probability(np.where(switch == 1, a, b)):.3f}  (exact 0.400)")
print(f"a AND a     = {bitstream_to_probability(a & a):.3f}  (no square: the streams are the same)")
```

```text
a * b       = 0.121  (exact 0.120)
(a + b) / 2 = 0.398  (exact 0.400)
a AND a     = 0.199  (no square: the streams are the same)
```

`BitstreamEncoder` maps any range to a stream: give `x_min` and `x_max`. A value outside the range is set to
the nearer end. More on encodings is in the [encoding guide](encoding_guide.md).

## 4. Neurons

### A stochastic neuron

`StochasticLIFNeuron` is a leaky integrate-and-fire neuron with optional noise. Each call of `step` takes the
input current and returns 1 for a spike:

```python
from sc_neurocore import StochasticLIFNeuron

for noise in (0.0, 0.1):
    neuron = StochasticLIFNeuron(v_threshold=1.0, tau_mem=20.0, noise_std=noise, seed=3)
    spikes = sum(neuron.step(0.06) for _ in range(1000))
    print(f"noise {noise}: {spikes} spikes in 1000 steps")
```

```text
noise 0.0: 28 spikes in 1000 steps
noise 0.1: 36 spikes in 1000 steps
```

### The model catalogue

The catalogue holds published neuron models under one interface. The registry lists them by name:

```python
from sc_neurocore.neurons.model_registry import MODEL_MODULES
from sc_neurocore.neurons.models import HodgkinHuxleyNeuron

print("HodgkinHuxleyNeuron" in MODEL_MODULES)
neuron = HodgkinHuxleyNeuron()
spikes = sum(neuron.step(10.0) for _ in range(1000))
print(f"{spikes} spikes, membrane at {neuron.v:.1f} mV")
```

```text
True
63 spikes, membrane at -66.8 mV
```

Each model has its own units, time step and ranges. They are stated in its
[reference page](../api/neuron_models.md). Do not carry a current from one model over to another one.

### Your own equation

`from_equations` builds a neuron from a differential equation, a threshold and a reset:

```python
from sc_neurocore.neurons.equation_builder import from_equations

neuron = from_equations(
    "dv/dt = (-(v - E_L) + R * I) / tau",
    threshold="v > -50",
    reset="v = -65",
    params={"E_L": -65.0, "R": 10.0, "tau": 10.0},
    init={"v": -65.0},
    dt=0.1,
)
spikes = sum(neuron.step(I=2.0) for _ in range(2000))
print(f"{spikes} spikes in 2000 steps")
```

```text
14 spikes in 2000 steps
```

An equation holds arithmetic and a fixed set of functions. Anything else is refused when the neuron is
built. The text is checked and never handed to Python's `eval`.

## 5. Layers

`VectorizedSCLayer` multiplies inputs and weights as bitstreams. Its result approaches the matrix product:

```python
import numpy as np
from sc_neurocore import VectorizedSCLayer

layer = VectorizedSCLayer(n_inputs=4, n_neurons=2, length=4096, seed=7, use_gpu=False)
inputs = np.array([0.3, 0.7, 0.5, 0.2])
print("streams:", np.round(layer.forward(inputs), 2))
print("exact:  ", np.round(layer.weights @ inputs, 2))
```

```text
streams: [1.22 0.86]
exact:   [1.25 0.87]
```

Other layers, such as convolution, recurrence and attention, are described in the
[layer reference](../api/layers.md).

## 6. Networks

A network consists of populations, projections between them, stimuli and monitors. The network below has 80
excitatory and 20 inhibitory neurons. Independent random spikes drive the excitatory ones:

```python
from sc_neurocore import StochasticLIFNeuron
from sc_neurocore.network.monitor import SpikeMonitor
from sc_neurocore.network.network import Network
from sc_neurocore.network.population import Population
from sc_neurocore.network.projection import Projection
from sc_neurocore.network.stimulus import PoissonInput


def firing_rates(inhibition):
    rest = {"refractory_period": 2}
    exc = Population(StochasticLIFNeuron, n=80, params=rest, label="exc")
    inh = Population(StochasticLIFNeuron, n=20, params=rest, label="inh")
    exc_spikes, inh_spikes = SpikeMonitor(exc), SpikeMonitor(inh)
    network = Network(
        exc,
        inh,
        PoissonInput(n=80, rate_hz=200.0, weight=8.0, dt=0.001, seed=1),
        Projection(exc, inh, weight=0.8, probability=0.3, seed=2),
        Projection(inh, exc, weight=inhibition, probability=0.3, seed=3),
        exc_spikes,
        inh_spikes,
    )
    network.run(duration=1.0, dt=0.001, backend="python")
    return exc_spikes.count / 80, inh_spikes.count / 20


for inhibition in (0.0, -4.0):
    exc_rate, inh_rate = firing_rates(inhibition)
    print(f"inhibition {inhibition}: excitatory {exc_rate:.0f} Hz, inhibitory {inh_rate:.0f} Hz")
```

```text
inhibition 0.0: excitatory 143 Hz, inhibitory 320 Hz
inhibition -4.0: excitatory 15 Hz, inhibitory 136 Hz
```

Times are in seconds; the refractory period counts steps, here of one millisecond. A stimulus drives the first population unless its `target` names another one. A
monitor holds `count` and `spike_trains` after the run.

`run` has a Python, a Rust and an MPI backend. The Rust backend supports a part of the models and no stimuli
inside the network, and refuses a network it cannot run. `backend="python"` always uses the reference. The
[network tutorial](../tutorials/31_network_simulation_engine.md) shows delays, plasticity and topologies.

## 7. Learning

`StochasticSTDPSynapse` strengthens its weight when input and output spike together and weakens it when
only the input does:

```python
from sc_neurocore import StochasticSTDPSynapse


def weight_after(output_bit):
    synapse = StochasticSTDPSynapse(w_min=0.0, w_max=1.0, w=0.5, length=64, seed=5)
    for _ in range(30):
        synapse.process_step(pre_bit=1, post_bit=output_bit)
    return synapse.w


print(f"input and output together: {weight_after(1):.2f}")
print(f"input alone:               {weight_after(0):.2f}")
```

```text
input and output together: 0.79
input alone:               0.35
```

Networks can also be trained with surrogate gradients in PyTorch, and a trained network can be converted to
spiking form. See [SC for ML engineers](SC_FOR_ML_ENGINEERS.md) and the
[training reference](../api/training.md).

## 8. From a model to hardware

### Fixed point first

Hardware computes with whole numbers. `FixedPointLIFNeuron` is the reference that the generated logic has
to match bit by bit. Give both the same rest after a spike: without a number the class rests for 2 steps and the
Verilog module for none. With 8 fraction bits, 256 stands for 1.0:

```python
from sc_neurocore import FixedPointLIFNeuron

neuron = FixedPointLIFNeuron(data_width=16, fraction=8, v_threshold=256)
spikes = sum(neuron.step(leak_k=13, gain_k=256, I_t=20)[0] for _ in range(200))
print(f"{spikes} spikes in 200 steps")
```

```text
8 spikes in 200 steps
```

### Verilog from an equation

```python
from sc_neurocore.compiler import compile_to_verilog
from sc_neurocore.neurons.equation_builder import from_equations

neuron = from_equations(
    "dv/dt = (-(v - E_L) + R * I) / tau",
    threshold="v > -50",
    reset="v = -65",
    params={"E_L": -65.0, "R": 10.0, "tau": 10.0},
    init={"v": -65.0},
    dt=0.1,
)
verilog = compile_to_verilog(neuron, module_name="my_neuron", data_width=32, fraction=16)
print(verilog.splitlines()[-1], "of", "my_neuron" if "module my_neuron" in verilog else "?")
```

```text
endmodule of my_neuron
```

A fixed-point word has a largest value. A parameter that does not fit is refused with a format that holds it. An
intermediate result can leave its word as well, and then the circuit computes another number than the equation.
`analyse_arithmetic` follows one step for all inputs in the ranges that you state:

```python
from sc_neurocore.compiler import compile_to_verilog
from sc_neurocore.compiler.arithmetic_analysis import analyse_arithmetic
from sc_neurocore.compiler.q_format import QFormat
from sc_neurocore.neurons.equation_builder import from_equations


def membrane(capacitance):
    return from_equations(
        "dv/dt = (-v + 10 * I) / C",
        threshold="v > 1",
        reset="v = 0",
        params={"C": capacitance},
        init={"v": 0.0},
        dt=0.1,
    )


for current in (12, 13):
    ranges = {"v": (-1, 1), "I": (0, current)}
    report = analyse_arithmetic(membrane(20.0), QFormat(8, 8), bounds=ranges)
    print(f"currents up to {current}: {report.verdict}")
try:
    compile_to_verilog(membrane(200.0), module_name="slow", data_width=16, fraction=8)
except ValueError as refusal:
    print("refused:", refusal)
```

```text
currents up to 12: proven_fit
currents up to 13: possible_loss
refused: parameter C=200.0 outside signed Q8.8 range [-128.0, 127.99609375]. Use more integer bits. Smallest signed format for stored operands: Q9.3 (12 bits).
```

On the command line, `sc-neurocore compile` takes the same ranges with `--arithmetic-range`, and with
`--require-arithmetic-fit` it writes nothing unless they are proven to fit.

### Verilog of a network's top level

```python
from sc_neurocore.hdl_gen import VerilogGenerator

generator = VerilogGenerator(module_name="sc_network_top", bus_width=2)
generator.add_layer("Dense", "layer1", {"n_neurons": 4, "weights": [128, 64]})
for line in generator.generate().splitlines()[:6]:
    print(line)
```

```text
module sc_network_top (
    input wire clk,
    input wire rst_n,
    input wire [1:0] input_bus,
    output wire [3:0] output_bus
);
```

### The whole path in one command

```bash
sc-neurocore hardware-path --list
sc-neurocore hardware-path AdExNeuron --target ecp5 --output build/adex
```

The first command says for every catalogue model whether the path supports it on this computer, and why not
where it does not. The second one writes the logic, simulates it bit by bit against the fixed-point model
and synthesises it. It needs Icarus Verilog, a C compiler and Yosys, and refuses at the start when one is
missing. The [list of supported models](../_generated/hardware_path_support.md) is part of this
documentation.

Generated text is no proof that a design works on a device. The reports of the synthesis tool say whether it
fits and reaches its clock rate, and only a measurement on the board shows its power. The Python driver for
the PYNQ boards, `sc_neurocore.drivers`, cannot run a network on a board yet: in hardware mode `run_step`
raises `NotImplementedError`, and its emulation returns pseudo-random numbers.

Read on in [SC for hardware engineers](SC_FOR_HARDWARE_ENGINEERS.md), the
[co-simulation guide](cosimulation_guide.md) and [formal verification](formal_verification.md).

## 9. Exchange with other tools

| Format | Direction | Guide |
| --- | --- | --- |
| NIR | Import and export | [NIR integration](nir_integration.md) |
| NIR to Verilog | `sc-neurocore compile-nir` | [NIR to FPGA](nir_fpga_compilation.md) |
| NeuroML 2 | Import | [NeuroML import](neuroml_import.md) |
| SONATA | Import | [Adapters](../api/adapters.md) |
| Recordings of spikes | Compress, verify and read | [Codec command line](spike_codec_cli.md) |

## 10. Studio

```bash
pip install "sc-neurocore[studio]"
sc-neurocore studio
```

Studio opens in the browser and runs on your computer. You choose or write a model, run it, analyse its
behaviour, build networks and generate hardware text. The [Studio guide](studio.md) describes each view. On Linux
it can also run in a window of its own; the [installation page](../studio/manual/installation.md) says how.
Read the notes on accounts and backups there before other people get access to it.

## 11. The command line

| Command | Purpose |
| --- | --- |
| `sc-neurocore info` | Versions, optional parts and acceleration lanes |
| `sc-neurocore compile` | An equation to Verilog |
| `sc-neurocore hardware-path` | One model from its declaration to synthesis |
| `sc-neurocore compile-nir` | A NIR network to a Verilog bundle |
| `sc-neurocore resource-check` | Synthesise, place and route a circuit and judge its size and clock |
| `sc-neurocore deploy` | A project for an FPGA board or a browser |
| `sc-neurocore codec` | Compress, verify and read recordings |
| `sc-neurocore dataset` | Record, verify and split event data sets |
| `sc-neurocore studio` | Start Studio |

`sc-neurocore COMMAND --help` lists the options of each one.

## 12. The SCPN layer stack

`sc_neurocore.scpn` holds a stack of 16 coupled layers of phase oscillators. The package is marked as
research: it runs the equations of a theoretical model, and nothing in this library tests that model
against measurements.

```python
from sc_neurocore.scpn import create_full_stack, get_global_metrics, run_integrated_step

stack = create_full_stack()
for _ in range(10):
    outputs = run_integrated_step(stack, dt=0.01)
metrics = get_global_metrics(stack)
print(f"{len(stack)} layers, coherence of the first: {metrics['l1']:.3f}")
```

```text
16 layers, coherence of the first: 0.527
```

## 13. Private data

`SpikeLevelDP` puts random noise on a spike raster, and the federated module lets several participants train
without sending their data. Both state the privacy cost they account for, and both have conditions that you must
meet. Read [Privacy](../api/privacy.md) and [Federated learning](../api/federated.md) before you use them on
data about people.

## 14. Runs that can be repeated

- Give every object that draws random numbers a `seed`: encoders, neurons with noise, layers, stimuli and
  projections.
- Name the backend. The Python and the Rust backend may differ, at least in the last digits.
- Keep the version of the package and the time step with your results. Version 5.0.0 corrects many functions of 4.3.0,
  so the same call can give another number. The [changelog](../CHANGELOG.md) names each of them.

```python
from sc_neurocore import BitstreamEncoder

first = BitstreamEncoder(length=1024, seed=9).encode(0.3)
second = BitstreamEncoder(length=1024, seed=9).encode(0.3)
print("the same bits:", (first == second).all())
```

```text
the same bits: True
```

## 15. When something is refused

The library refuses an input it cannot treat correctly instead of guessing. The message names the reason:

```python
from sc_neurocore import VectorizedSCLayer
from sc_neurocore.neurons.equation_builder import from_equations

for build in (
    lambda: VectorizedSCLayer(n_inputs=0, n_neurons=2),
    lambda: from_equations("dv/dt = v.tofile(w)"),
):
    try:
        build()
    except ValueError as refusal:
        print("refused:", str(refusal).split(":")[0])
```

```text
refused: n_inputs must be >= 1, got 0
refused: Only a function under a plain name can be called in an equation
```

| Message | What to do |
| --- | --- |
| `ModuleNotFoundError` for `analysis`, `viz` or `drivers` | Use a source checkout; the wheel does not hold them |
| `Rust backend does not support …` | Run with `backend="python"`, or remove what the message names |
| An extra is required | Install it, for example `pip install "sc-neurocore[nir]"` |

Errors in the library itself belong into the
[issue tracker](https://github.com/anulum/sc-neurocore/issues). The [security policy](https://github.com/anulum/sc-neurocore/blob/main/SECURITY.md)
says how to report a vulnerability.

## 16. Where to read on

| You want to | Read |
| --- | --- |
| take the first steps with short examples | [Getting started](getting-started.md) |
| learn in order, from bitstreams to an FPGA | [Learning path](../LEARNING_PATH.md) |
| come from Brian2 or NEST | [SC for neuroscientists](SC_FOR_NEUROSCIENTISTS.md) |
| look up one line of code | [Cheat sheet](cheatsheet.md) |
| look up a class | [API reference](../API_REFERENCE.md) |
| know what each release changed | [Changelog](../CHANGELOG.md) |
