<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Getting started
-->

# Getting Started

This guide gets a new user from installation to the first useful SC-NeuroCore workflows. If you are evaluating the project rather than coding immediately, first read [Product Overview](../product_overview.md) and [Applications and Market](../applications_and_market.md).

The base install is intentionally small. Optional training, hardware, quantum, JAX, GPU, Studio, and research surfaces are installed only when the relevant workflow needs them.

## Choose your first route

| Goal | Start with | Why |
| --- | --- | --- |
| Learn the basic stochastic-computing idea | Bitstream encoder and `VectorizedSCLayer` examples below | They show probability-as-bitstream without optional dependencies. |
| Evaluate SNN modelling | Single-neuron, model-zoo, and network examples | They expose neuron dynamics before hardware-specific concerns. |
| Evaluate hardware potential | [FPGA in 20 Minutes](../tutorials/fpga_in_20_minutes.md) after this page | It connects quantisation, SC simulation, RTL export, and report boundaries. |
| Evaluate market or industrial fit | [Applications and Market](../applications_and_market.md) and [Industrial Applications](../api/industrial_applications.md) | They map use cases to evidence categories and deployment gaps. |
| Review evidence notebooks | [Notebook Guide](notebook_guide.md) | It separates onboarding notebooks from readiness and evidence notebooks. |

## Installation

```bash
# From PyPI
pip install sc-neurocore

# From source (editable Python package)
pip install -e .

# With development tools
pip install -e ".[dev]"

# Training with PyTorch-backed cells
pip install -e ".[training]"

# NIR interop (Norse, snnTorch, Lava-DL)
pip install -e ".[nir]"

# Research plotting/export stack
pip install -e ".[research]"

# GPU acceleration experiments (CuPy)
pip install -e ".[gpu]"

# Local full research environment only
pip install -e ".[full]"
```

`pip install sc-neurocore` installs the public Python package. If you are
editing the Rust bridge locally, install `bridge/` in the same environment or
run source-tree commands with `PYTHONPATH=src:bridge`. For the complete
dependency boundary, see [Install Profiles](install_profiles.md).

## Requirements

- Python 3.14 or 3.15
- NumPy >= 2.3.2
- SciPy >= 1.16.1
- PyTorch (optional, `pip install sc-neurocore[training]`)
- Numba (optional, `pip install sc-neurocore[accel]`)
- Matplotlib (optional, `pip install sc-neurocore[research]`)
- Hardware toolchains such as Vivado, Quartus, and Yosys are external and only
  needed for synthesis or implementation, not for the base package.

## Running Tests

```bash
# Full repository suite (long-running)
pytest tests/ -v --cov=sc_neurocore --cov-report=term

# Quick smoke test
pytest tests/test_integration.py -v
```

## First Steps

The output under each example is what the example prints. `tests/test_docs_printed_examples.py` runs them and
compares it. The two examples that draw plots run only where Matplotlib is installed.

### 1. Encode a Number as a Bitstream

```python
from sc_neurocore import BitstreamEncoder, bitstream_to_probability

encoder = BitstreamEncoder(x_min=0.0, x_max=1.0, length=1024, seed=42)
bitstream = encoder.encode(0.7)
print(f"Encoded 0.7 -> recovered {bitstream_to_probability(bitstream):.3f}")
```

```text
Encoded 0.7 -> recovered 0.696
```

### 2. Build a Layer of Neurons

```python
from sc_neurocore import VectorizedSCLayer

layer = VectorizedSCLayer(n_inputs=4, n_neurons=2, length=512, seed=7, use_gpu=False)
output = layer.forward([0.3, 0.7, 0.5, 0.2])
print("Outputs:", output.round(2))
```

```text
Outputs: [1.28 0.87]
```

### 3. Plot a Single Neuron

This example needs Matplotlib (`pip install "sc-neurocore[research]"`).

```python
import matplotlib.pyplot as plt
from sc_neurocore import StochasticLIFNeuron

neuron = StochasticLIFNeuron(tau_mem=10.0, dt=1.0, v_threshold=1.0, noise_std=0.05, seed=1)

potentials, spikes = [], []
for _ in range(100):
    spikes.append(neuron.step(0.15))
    potentials.append(neuron.v)

figure, (above, below) = plt.subplots(2, 1, figsize=(10, 6))
above.plot(potentials)
above.axhline(y=1.0, color="r", linestyle="--", label="Threshold")
above.set_ylabel("Voltage")
above.legend()
below.stem(spikes, linefmt="g-", markerfmt="go", basefmt=" ")
below.set_ylabel("Spike")
below.set_xlabel("Time (ms)")
figure.savefig("quickstart_output.png")
print(f"{sum(spikes)} spikes")
```

```text
8 spikes
```

### 4. Drive a Neuron with Bitstreams

The source multiplies each input with its weight as bitstreams and adds the products to a current:

```python
from sc_neurocore import StochasticLIFNeuron
from sc_neurocore.sources.bitstream_current_source import BitstreamCurrentSource

source = BitstreamCurrentSource(
    x_inputs=[0.8, 0.5, 0.2],
    weight_values=[1.0, 0.5, 0.0],
    x_min=0.0,
    x_max=1.0,
    w_min=0.0,
    w_max=1.0,
    seed=4,
)
neuron = StochasticLIFNeuron(resistance=20.0)
print(sum(neuron.step(source.step()) for _ in range(100)), "spikes")
```

```text
46 spikes
```

### 5. Run a Network from the Model Zoo

The ten [model zoo builders](../api/model_zoo.md) create untrained networks.
Run a balanced network, then inspect the three layers of a digit classifier.

```python
from sc_neurocore.model_zoo import brunel_balanced_network, mnist_classifier

network = brunel_balanced_network()
network.run(0.1)  # seconds
print([(population.label, population.n) for population in network.populations])

classifier = mnist_classifier()
print("MNIST classifier:", [population.n for population in classifier.populations])
```

```text
[('exc', 800), ('inh', 200)]
MNIST classifier: [784, 128, 10]
```

[Tutorial 35](../tutorials/35_model_zoo.md) shows how to reproduce the initial
connections. For inference on MNIST, follow the instructions for the
[trained convolutional network](../model_cards/mnist_conv.md) in a source checkout.

### 6. Build Your Own Network

```python
from sc_neurocore.network import Network, PoissonInput, Population, Projection, SpikeMonitor

exc = Population("Izhikevich2007Neuron", 80)
inh = Population("Izhikevich2007Neuron", 20)
exc_spikes, inh_spikes = SpikeMonitor(exc), SpikeMonitor(inh)
network = Network(
    exc,
    inh,
    PoissonInput(n=80, rate_hz=500.0, weight=500.0, seed=1),
    Projection(exc, inh, probability=0.1, weight=2000.0, seed=2),
    Projection(inh, exc, probability=0.1, weight=-400.0, seed=3),
    exc_spikes,
    inh_spikes,
)
network.run(duration=1.0, dt=0.001, backend="python")
print(f"{exc_spikes.count} excitatory and {inh_spikes.count} inhibitory spikes")
```

```text
385 excitatory and 14 inhibitory spikes
```

`run` has three backends: Python with NumPy, Rust, and MPI. The Rust backend takes the models that
`NetworkRunner.supported_models()` lists and no stimuli inside the network. With `backend="auto"` the
network uses Rust where it can and Python otherwise.

### 7. Research Modules

Three packages follow theoretical models. They run their equations; nothing in this library tests those
models against measurements.

```python
from sc_neurocore.neurons.models.arcane_neuron import ArcaneNeuron
from sc_neurocore.scpn import create_full_stack, get_global_metrics, run_integrated_step

stack = create_full_stack()
run_integrated_step(stack, dt=0.01)
print(f"{len(get_global_metrics(stack))} layers in the SCPN stack")

neuron = ArcaneNeuron()
for step in range(500):
    neuron.step(current=0.8 if step < 200 else 0.1)
print(f"ArcaneNeuron after {neuron.get_state()['total_steps']} steps")
```

```text
16 layers in the SCPN stack
ArcaneNeuron after 500 steps
```

The identity substrate is a network that is stimulated with text and can be stored in a file:

```python
from sc_neurocore.identity import Checkpoint, IdentitySubstrate, StateDecoder

substrate = IdentitySubstrate(n_cortical=200, n_inhibitory=80, n_memory=40)
substrate.inject_experience("The cat sat on the mat. It was a rainy day.")
substrate.run(duration=0.1)
print(StateDecoder(substrate).generate_priming_context().split(".")[0])

Checkpoint.save(substrate, "identity_checkpoint.npz")
print(type(Checkpoint.load("identity_checkpoint.npz")).__name__, "restored")
```

```text
Substrate active: 300 steps
IdentitySubstrate restored
```

## Parts That Need a Source Checkout

`sc_neurocore.analysis`, `sc_neurocore.viz` and `sc_neurocore.drivers` are not in the wheel. Install the
library from a source checkout (`pip install -e ".[dev]"`) before you import them.

### Analyse Spike Trains

`sc_neurocore.analysis` offers functions for statistics, variability, distances, correlation, spectra,
information theory, causality, decoding, point processes and patterns. They take binary spike trains and use
NumPy and SciPy:

```python
import numpy as np
from sc_neurocore.analysis import cv_isi, firing_rate

train = (np.random.default_rng(1).random(10_000) < 0.02).astype(int)
print(f"{firing_rate(train, dt=0.001):.1f} Hz, variation of the intervals {cv_isi(train, dt=0.001):.2f}")
```

```text
19.1 Hz, variation of the intervals 0.97
```

See the [Spike Train Analysis tutorial](../tutorials/23_spike_train_analysis.md) and the
[API reference](../api/analysis.md) for the full list.

### Plot What a Network Did

```python
from sc_neurocore.network import Network, PoissonInput, Population, SpikeMonitor, StateMonitor
from sc_neurocore.viz.plots import firing_rate_plot, raster_plot, voltage_trace

cells = Population("Izhikevich2007Neuron", 20)
spikes, states = SpikeMonitor(cells), StateMonitor(cells, variables=["v"])
Network(cells, PoissonInput(n=20, rate_hz=500.0, weight=500.0, seed=1), spikes, states).run(0.2)

for name, axes in {
    "raster": raster_plot(spikes),
    "voltage": voltage_trace(states, neuron_ids=[0, 1, 2]),
    "rate": firing_rate_plot(spikes, bin_ms=10),
}.items():
    axes.figure.savefig(f"{name}.png")
    print(f"{name}.png")
```

```text
raster.png
voltage.png
rate.png
```

### The Driver for PYNQ Boards

```python
from sc_neurocore.drivers.sc_neurocore_driver import SC_NeuroCore_Driver

driver = SC_NeuroCore_Driver(mode="EMULATION", seed=1)
print(driver.run_step([0.5, 0.8, 0.1]).shape)
```

```text
(16,)
```

The emulation returns pseudo-random numbers and shows the order of the calls only. `mode="HARDWARE"` loads a
bitstream on a PYNQ-Z1 or PYNQ-Z2, but `run_step` cannot transfer data to the board yet and raises
`NotImplementedError`. The [FPGA Toolchain Guide](../hardware/FPGA_TOOLCHAIN_GUIDE.md) says how to build a
bitstream.

## The Dense Layer of the Rust Engine

`sc_neurocore_engine.DenseLayer` has several methods for the same product. Use `forward_fast` for one input
and `forward_batch_numpy` for a batch. The [benchmarks](../benchmarks/BENCHMARKS.md) compare them with
`forward`.

## Networks on Several Computers

```bash
pip install "sc-neurocore[mpi]"
mpirun -np 4 python my_large_network.py
```

In the script, build the network as above and run it with `network.run(duration=1.0, backend="mpi")`. The
populations are then distributed over the processes; [Tutorial 36](../tutorials/36_mpi_distributed.md) shows
a complete program.

## What's Next?

- [Learning Path](../LEARNING_PATH.md) — 8-level progression from beginner to FPGA deployment
- [SC for Neuroscientists](SC_FOR_NEUROSCIENTISTS.md) — if you know Brian2/NEST
- [SC for ML Engineers](SC_FOR_ML_ENGINEERS.md) — if you know PyTorch/JAX
- [SC for Hardware Engineers](SC_FOR_HARDWARE_ENGINEERS.md) — if you know Verilog/VHDL
- [User Manual](USER_MANUAL.md) — the whole library once, with the output of every example
