<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Guide for research groups in neuroscience, hardware and machine learning
-->

# SC-NeuroCore for Research Labs

This page is for groups that want to try SC-NeuroCore for simulation, for training or for hardware. Each part shows
one short example, says what it does not cover and names the page to read next.

```bash
pip install sc-neurocore
```

It runs on Python 3.14 and 3.15 under Linux, macOS and Windows. `numpy`, `scipy`, `defusedxml`, `tomli-w` and
`typing-extensions` are the hard runtime dependencies. PyTorch, NIR, plotting and other large packages come with an
extra such as `sc-neurocore[training]`; [Install Profiles](install_profiles.md) lists them all.

The folders `examples`, `notebooks`, `hdl` and `benchmarks`, and some research subpackages, exist only in a source
checkout; [Supported Workflows](supported_workflows.md) says which.

## Neuroscience

A neuron is an object with a method `step(current)`. This one integrates its input and fires at a threshold:

```python
from sc_neurocore import StochasticLIFNeuron

neuron = StochasticLIFNeuron(v_threshold=1.0, tau_mem=20.0, noise_std=0.0)
print(sum(neuron.step(0.8) for _ in range(500)), "spikes in 500 steps")
```

```text
250 spikes in 500 steps
```

The [catalogue](../api/neuron_models.md) describes the other models, from McCulloch and Pitts to Hodgkin and Huxley
and neurons of neuromorphic chips. Each page gives the source of the equations and what was checked against it.

Populations and connections make a network. The model zoo has ready ones:

```python
from sc_neurocore.model_zoo import brunel_balanced_network

network = brunel_balanced_network(n_exc=80, n_inh=20)
network.run(duration=0.1, dt=0.001)  # seconds
for monitor in network.spike_monitors:
    print(monitor.label, monitor.count)
```

```text
exc_spikes 7676
inh_spikes 1951
```

These networks have the structure of a published one and not its results: here the input is so strong that nearly
every neuron fires in every step. For the network of Brunel's paper beside Brian2 use
[Tutorial 06](../tutorials/06_brunel_network_translation.md).

Brian2, NEST and NEURON solve your own equations with chosen methods and have been tested against each other for years.
Use them when that is what you need. SC-NeuroCore is of use when the same neuron shall also run in fixed-point
hardware, and you want to see before a synthesis what the short numbers change.

Read next: [SC for Neuroscientists](SC_FOR_NEUROSCIENTISTS.md),
[Build and Run a Network](../tutorials/31_network_simulation_engine.md),
[Spike Train Analysis](../tutorials/23_spike_train_analysis.md) (source checkout).

## Hardware

`FixedPointLIFNeuron` computes with the integers of the Verilog module `sc_lif_neuron`. A co-simulation runs both with
the same inputs and compares every step:

```python
from sc_neurocore import FixedPointLIFNeuron

neuron = FixedPointLIFNeuron(v_threshold=256, refractory_period=2)  # 256 stands for 1.0
print(sum(neuron.step(leak_k=13, gain_k=256, I_t=20)[0] for _ in range(200)), "spikes in 200 steps")
```

```text
8 spikes in 200 steps
```

`VerilogGenerator` in `sc_neurocore.hdl_gen` writes a top module for a list of layers; `examples/06_hdl_generation.py`
shows it. In a source checkout this synthesises the shipped modules for the Xilinx 7-series, with
[Yosys](https://github.com/YosysHQ/yosys) and `sv2v` on the path:

```bash
python tools/yosys_synth.py --markdown
```

The recorded run gives 1,459 LUTs, 1,239 flip-flops and 37 DSP slices for `sc_neurocore_top` with 3 inputs and 7
neurons ([comparison](../benchmarks/comparison.md)). That is an estimate before placement and routing. The modules have
95 SymbiYosys proof jobs and 656 formal statements (439 assert, 139 assume, 78 cover). No result of a board is
recorded in this project: plan the bring-up and the measurement of power and speed yourself, with the tools of the
chip's maker.

Read next: [SC for Hardware Engineers](SC_FOR_HARDWARE_ENGINEERS.md),
[FPGA in 20 Minutes](../tutorials/fpga_in_20_minutes.md),
[Compare the Python Model With the Hardware](../tutorials/09_hardware_cosimulation.md),
[FPGA Toolchain Guide](../hardware/FPGA_TOOLCHAIN_GUIDE.md).

## Machine learning

The extra `training` brings PyTorch. A spiking network trains with surrogate gradients and gives its weights as the
probabilities that bitstreams need:

```python
from sc_neurocore.training import SpikingNet

model = SpikingNet(n_input=784, n_hidden=128, n_output=10)
for layer in model.to_sc_weights():
    weight = layer["weight"]
    print(tuple(weight.shape), bool(0 <= weight.min() and weight.max() <= 1))
```

```text
(128, 784) True
(128, 128) True
(10, 128) True
```

`examples/mnist_conv_train.py` in a source checkout trains a convolutional network on MNIST. The recorded run of 26 March
2026 reached 99.49 % on the test set (`benchmarks/results/mnist_conv_accuracy_reproducibility.json`). That is the
accuracy in floating point. The step to bitstreams costs some of it; measure how much for your own network.

Networks of snnTorch, Norse, SpikingJelly and others come in through [NIR](nir_integration.md) with the extra `nir`.
snnTorch has more users and more teaching material; take it when you only want to train.

Read next: [SC for ML Engineers](SC_FOR_ML_ENGINEERS.md),
[Train a Network with Surrogate Gradients](../tutorials/03_surrogate_gradient_training.md),
[Classify Digits With Bitstreams](../tutorials/07_mnist_sc_classification.md).

## The Rust engine

The separate package `sc_neurocore_engine` computes many neurons and bitstreams in compiled code. SC-NeuroCore runs
without it and uses it once it is installed; the few functions that need it say so on their pages.

```bash
pip install sc_neurocore_engine
```

## Licence and contact

The licence is AGPL-3.0: research and teaching may use everything at no cost, and whoever passes on a changed version
or offers it over a network has to publish its source under the same licence. For other terms there is a
[commercial licence](../pricing.md), with a discount for universities on request.

Questions go to the [discussions](https://github.com/anulum/sc-neurocore/discussions), faults to the
[issues](https://github.com/anulum/sc-neurocore/issues), everything else to
[protoscience@anulum.li](mailto:protoscience@anulum.li).
