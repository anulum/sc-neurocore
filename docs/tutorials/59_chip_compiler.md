<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 59: Does My Network Fit This Chip?

`compile_for_chip` compares the layers of a spiking network with a description of a neuromorphic chip.
It spreads the neurons over the cores, rounds the weights to the width of the chip and lists what does
not fit. Use it to choose a chip or the size of a layer early. It writes no program for the chip: for
that you need the software of the vendor.

## 1. The chips it knows

```python
from sc_neurocore.chip_compiler import BUILTIN_CHIPS

for name, chip in BUILTIN_CHIPS.items():
    core = chip.core
    stored = f"{core.max_synapses:,} weights" if core.max_synapses else "no limit named"
    print(f"{name:13}{chip.total_cores:4} cores of {core.max_neurons:5} neurons, {stored:15} "
          f"of {core.weight_bits:2} bits, {', '.join(core.supported_neuron_types)}")
```

```text
loihi2        128 cores of  8192 neurons, 131,072 weights of  8 bits, LIF, ALIF, Izhikevich, Compartmental
xylo            1 cores of  1000 neurons, no limit named  of  8 bits, IAF, LIF
speck           9 cores of 16384 neurons, 16,384 weights  of  8 bits, IAF
akida          80 cores of 15000 neurons, no limit named  of  4 bits, IF, LIF
spinnaker2    152 cores of  1024 neurons, no limit named  of 16 bits, LIF, Izhikevich, HH, Custom
brainscales2    1 cores of   512 neurons, no limit named  of  6 bits, AdEx, LIF
```

Some numbers come from the makers of the chips, the rest are estimates of this package;
[the reference](../api/chip_compiler.md#chip-descriptions) says which. The nine cores of a Speck differ, so the table
gives what each of them has at least. Compare with the documents of the maker before you decide, and give the chip a
description of your own (section 5) where they differ.

## 2. A first answer

Every layer is a pair of the number of its inputs and the number of its neurons. The weights stand as neurons by inputs:

```python
import numpy as np
from sc_neurocore.chip_compiler import compile_for_chip

rng = np.random.default_rng(42)
layers = [(784, 256), (256, 10)]
weights = [0.1 * rng.standard_normal((neurons, inputs)) for inputs, neurons in layers]

result = compile_for_chip(layers, weights, neuron_types=["LIF", "LIF"], target="loihi2")
print(result.summary())
```

```text
Compilation [loihi2]: SUCCESS
  Cores: 2
  Neurons: 266
  Weight precision: 8-bit
```

The layers are packed one after another. A core takes neurons as long as it has room for them and for their weights, so
two small layers share a core, and a layer that is too large goes on in the next:

```python
for piece in result.core_mappings:
    print(f"core {piece.core_id}: layer {piece.layer_index}, neurons {piece.neuron_start} to "
          f"{piece.neuron_end - 1}, {piece.n_synapses:,} weights")
```

```text
core 0: layer 0, neurons 0 to 166, 130,928 weights
core 1: layer 0, neurons 167 to 255, 69,776 weights
core 1: layer 1, neurons 0 to 9, 2,560 weights
```

Here the weights set the limit: a core would hold 8,192 neurons, but only 131,072 weights. A weight of zero needs no
connection and is not counted, so a pruned network needs fewer cores.

## 3. What rounding does to the weights

`quantized_weights` holds the weights as the chip would store them. The largest weight of a matrix sets
the step, so few bits and one far outlier cost the most:

```python
for name in ("spinnaker2", "loihi2", "brainscales2", "akida"):
    rounded = compile_for_chip(layers, weights, target=name)
    error = np.std(rounded.quantized_weights[0] - weights[0]) / np.std(weights[0])
    print(f"{name:13}{rounded.weight_bits:2} bits: error {error:6.2%} of the spread of the weights")
```

```text
spinnaker2   16 bits: error  0.00% of the spread of the weights
loihi2        8 bits: error  1.14% of the spread of the weights
brainscales2  6 bits: error  4.65% of the spread of the weights
akida         4 bits: error 20.61% of the spread of the weights
```

The compiler warns when the squared error of a matrix exceeds one percent of its mean square. What the
rounding does to the accuracy only a test with the rounded weights tells you.

## 4. Compare chips

```python
for name in BUILTIN_CHIPS:
    result = compile_for_chip(layers, weights, neuron_types=["LIF", "LIF"], target=name)
    print(f"{name:13}{'fits' if result.success else 'does not fit'}, {result.total_cores_used} cores")
    for remark in result.violations + result.warnings:
        print(f"    {remark}")
```

```text
loihi2       fits, 2 cores
xylo         fits, 1 cores
speck        does not fit, 13 cores
    Layer 0: neuron type 'LIF' not supported on speck. Supported: ['IAF']
    Layer 1: neuron type 'LIF' not supported on speck. Supported: ['IAF']
    Needs 13 cores but speck has 9
akida        fits, 1 cores
    Weight quantisation to 4-bit introduces 4.2% relative error
    Weight quantisation to 4-bit introduces 2.3% relative error
spinnaker2   fits, 1 cores
brainscales2 does not fit, 1 cores
    Layer 0: 784 inputs of one neuron exceed brainscales2 max 256
    brainscales2 has 20% analog noise CV. Use variation-aware training (digital_twin.FPGAMismatchModel)
```

`success` is true when nothing violates a limit; warnings do not change it. The checks are:

| Check | Compared with |
|-------|---------------|
| neurons of the whole network | cores times neurons of a core |
| cores after the layers are packed | `total_cores` |
| connections that arrive at one neuron | `max_synapses_per_neuron`, and `max_synapses` of a core |
| connections that leave one input of a layer | `max_fan_out` |
| neuron model of each layer, if you name it in `neuron_types` | `supported_neuron_types` |
| longest delay of each layer, if you name it in `max_delays` | `max_delay_steps` |
| learning rule of each layer, if you name it in `learning_rules` | `learning_rules` of the core |
| one matrix for each layer, of the right shape, finite and not empty | — |

A chip has more limits than these. The routes between its cores, the rate of spikes they carry and the memory for the
state of a synapse are not looked at.

Delays and learning are asked for by layer:

```python
result = compile_for_chip(layers, target="brainscales2", max_delays=[0, 12], learning_rules=["STDP", None])
for remark in result.violations:
    print(remark)
```

```text
Layer 1: delay of 12 steps exceeds brainscales2 max 4
Layer 0: 784 inputs of one neuron exceed brainscales2 max 256
```

## 5. Describe your own chip

```python
from sc_neurocore.chip_compiler import ChipSpec, CoreSpec

my_chip = ChipSpec(
    name="my_asic",
    vendor="My Lab",
    total_cores=2,
    core=CoreSpec(
        max_neurons=512,
        max_synapses_per_neuron=2048,
        weight_bits=8,
        supported_neuron_types=["LIF", "ALIF"],
    ),
)
print(compile_for_chip([(128, 600), (600, 10)], neuron_types=["LIF", "HH"], target=my_chip).summary())
```

```text
Compilation [my_asic]: FAILED
  Cores: 2
  Neurons: 610
  Weight precision: 8-bit
  [VIOLATION] Layer 1: neuron type 'HH' not supported on my_asic. Supported: ['LIF', 'ALIF']
```

The same description can live in a JSON file with the names of the parameters as keys;
`load_chip_spec(path)` reads it and refuses unknown or missing entries.

## Further reading

- [Chip compiler](../api/chip_compiler.md) lists the parameters.
- [Tutorial 77: Quantisation-Aware Training](77_qat.md) trains a network for weights of few bits.
- Intel Labs: Taking neuromorphic computing to the next level with Loihi 2. Technology brief, 2021.
- [Sinabs: Overview of Speck](https://sinabs.readthedocs.io/main/speck/overview.html) and
  [Rockpool: Overview of the Xylo family](https://rockpool.ai/devices/xylo-overview.html).
- [The SpiNNaker2 chip: a many-core platform for flexible and scalable brain-inspired computing](https://arxiv.org/abs/2607.24396).
- C. Pehle et al.: The BrainScaleS-2 accelerated neuromorphic system with hybrid plasticity.
  Frontiers in Neuroscience 16, 795876, 2022.
