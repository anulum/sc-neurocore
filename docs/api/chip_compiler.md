# Chip Compiler

Checks whether a spiking network fits a neuromorphic chip and spreads its neurons over the cores. Loihi 2, SynSense
Xylo and Speck, BrainChip Akida, SpiNNaker2 and BrainScaleS-2 are described; a JSON file describes any other chip. The
result is a plan with rounded weights, not a program for the chip.

```python
from sc_neurocore.chip_compiler import compile_for_chip

plan = compile_for_chip([(100, 3000), (3000, 10)], target="loihi2", max_delays=[0, 80])
print(plan.summary())
print([(piece.core_id, piece.layer_index, piece.n_neurons) for piece in plan.core_mappings])
```

```text
Compilation [loihi2]: FAILED
  Cores: 3
  Neurons: 3010
  Weight precision: 8-bit
  [VIOLATION] Layer 1: delay of 80 steps exceeds loihi2 max 63
[(0, 0, 1310), (1, 0, 1310), (2, 0, 380), (2, 1, 10)]
```

[Tutorial 59](../tutorials/59_chip_compiler.md) goes through the checks one by one.

## Chip descriptions

::: sc_neurocore.chip_compiler.chip_spec
    options:
      show_root_heading: true
      members:
        - ChipSpec
        - CoreSpec
        - load_chip_spec
        - BUILTIN_CHIPS

`load_chip_spec()` reads a description from a UTF-8 JSON file. It refuses a file that is not an object, missing or
unknown fields, values of the wrong type, numbers that are not finite and routing topologies it does not know.

| Built-in chip | Taken from its makers | Estimate of this package |
|---------------|-----------------------|--------------------------|
| `loihi2` | cores, neurons and weight memory of a core ([Intel technology brief](https://www.intel.com/content/www/us/en/research/neuromorphic-computing-loihi-2-technology-brief.html)) | the rest |
| `xylo` | neurons, weight width ([Rockpool](https://rockpool.ai/devices/xylo-overview.html), XyloAudio 2) | the rest |
| `speck` | cores, weight width, neurons and weights of the smallest cores ([Sinabs](https://sinabs.readthedocs.io/main/speck/overview.html)) | the rest |
| `brainscales2` | neurons, inputs of a neuron ([Pehle et al. 2022](https://doi.org/10.3389/fnins.2022.795876)) | the rest |
| `akida` | neurons of the chip ([announcement](https://www.eejournal.com/industry_news/brainchip-announces-the-akida-architecture-a-neuromorphic-system-on-chip/)), weight width ([user guide](https://doc.brainchipinc.com/user_guide/akida.html)) | the rest |
| `spinnaker2` | cores, neurons of the chip ([arXiv:2607.24396](https://arxiv.org/abs/2607.24396)) | the rest |

Akida learns only in a last fully connected layer with weights of one bit. The description has no field for that.

## Compiler

::: sc_neurocore.chip_compiler.compiler
    options:
      show_root_heading: true
      members:
        - compile_for_chip
        - CompilationResult
        - CoreMapping
