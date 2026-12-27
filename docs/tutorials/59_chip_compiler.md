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
    print(f"{name:13}{chip.total_cores:4} cores of {core.max_neurons:5} neurons, "
          f"{core.weight_bits:2}-bit weights, {', '.join(core.supported_neuron_types)}")
```

```text
loihi2        128 cores of   128 neurons,  8-bit weights, LIF, ALIF, Izhikevich, Compartmental
xylo            1 cores of  1000 neurons,  8-bit weights, IAF, LIF
speck           1 cores of 32768 neurons,  4-bit weights, IAF
akida          80 cores of   256 neurons,  4-bit weights, IF, LIF
spinnaker2    152 cores of  1024 neurons, 16-bit weights, LIF, Izhikevich, HH, Custom
brainscales2    1 cores of   512 neurons,  6-bit weights, AdEx, LIF
```

These are the numbers of the package, not a data sheet. They are rounded, some are lower than the chip
allows, and new versions of a chip change them. Compare them with the vendor's documents before you
decide, and give the chip a description of your own (section 5) where they differ.

## 2. A first answer

Every layer is a pair of the number of its inputs and the number of its neurons:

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
  Cores: 3
  Neurons: 266
  Weight precision: 8-bit
```

A layer with more neurons than one core holds is cut into pieces, and every piece gets a core of its
own. Two small layers never share a core, so a chip with a single core takes one layer only:

```python
for piece in result.core_mappings:
    print(f"core {piece.core_id}: layer {piece.layer_index}, "
          f"neurons {piece.neuron_start} to {piece.neuron_end - 1}")
```

```text
core 0: layer 0, neurons 0 to 127
core 1: layer 0, neurons 128 to 255
core 2: layer 1, neurons 0 to 9
```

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
loihi2       fits, 3 cores
xylo         does not fit, 2 cores
    Needs 2 cores but xylo has 1
speck        does not fit, 2 cores
    Layer 0: neuron type 'LIF' not supported on speck. Supported: ['IAF']
    Layer 1: neuron type 'LIF' not supported on speck. Supported: ['IAF']
    Needs 2 cores but speck has 1
    Weight quantisation to 4-bit introduces 4.2% relative error
    Weight quantisation to 4-bit introduces 2.3% relative error
akida        fits, 2 cores
    Weight quantisation to 4-bit introduces 4.2% relative error
    Weight quantisation to 4-bit introduces 2.3% relative error
spinnaker2   fits, 2 cores
brainscales2 does not fit, 2 cores
    Needs 2 cores but brainscales2 has 1
    brainscales2 has 20% analog noise CV. Use variation-aware training (digital_twin.FPGAMismatchModel)
```

`success` is true when nothing violates a limit; warnings do not change it. The checks are:

| Check | Compared with |
|-------|---------------|
| neurons of the whole network | cores times neurons of a core |
| cores after the layers are cut | `total_cores` |
| neuron type of each layer, if you name it | `supported_neuron_types` |
| neurons of a layer, as the connections that leave each of its inputs | `max_fan_out` |
| weights are finite, and not empty | — |

Three limits of a description are not checked: the inputs of one neuron (`max_synapses_per_neuron`), the
longest delay and the learning rules. Look at the inputs yourself:

```python
for name, chip in BUILTIN_CHIPS.items():
    limit = chip.core.max_synapses_per_neuron
    crowded = [number for number, (inputs, _) in enumerate(layers) if inputs > limit]
    if crowded:
        print(f"{name}: more than {limit} inputs for each neuron in layer {crowded}")
```

```text
speck: more than 512 inputs for each neuron in layer [0]
brainscales2: more than 256 inputs for each neuron in layer [0]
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
  Cores: 3
  Neurons: 610
  Weight precision: 8-bit
  [VIOLATION] Layer 1: neuron type 'HH' not supported on my_asic. Supported: ['LIF', 'ALIF']
  [VIOLATION] Needs 3 cores but my_asic has 2
```

The same description can live in a JSON file with the names of the parameters as keys;
`load_chip_spec(path)` reads it and refuses unknown or missing entries.

## Further reading

- [Chip compiler](../api/chip_compiler.md) lists the parameters.
- [Tutorial 77: Quantisation-Aware Training](77_qat.md) trains a network for weights of few bits.
- M. Davies et al.: Loihi: a neuromorphic manycore processor with on-chip learning. IEEE Micro 38, 82–99, 2018.
- C. Mayr et al.: SpiNNaker 2: a 10 million core processor system for brain simulation and machine learning.
  arXiv:1911.02385, 2019.
- C. Pehle et al.: The BrainScaleS-2 accelerated neuromorphic system with hybrid plasticity.
  Frontiers in Neuroscience 16, 795876, 2022.
