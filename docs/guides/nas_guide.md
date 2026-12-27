# Architecture Search for an FPGA

`nas` looks for spiking networks that are accurate, cheap in energy and small enough for an FPGA. LUTs and energy are
estimates of the [energy model](../api/energy.md), no measurements. [Tutorial 51](../tutorials/51_nas.md) goes through
a search with a real task.

## Quick start

```python
from sc_neurocore.nas import SearchSpace, nas

space = SearchSpace(
    n_inputs=64,        # an image of 8 by 8 pixels
    n_outputs=10,       # ten classes
    min_layers=1,
    max_layers=3,       # the output layer included
)
result = nas(space, target="ice40", population_size=50, generations=20)

best = result.best_accuracy()
print("most accurate:", best.layer_widths, best.bitstream_lengths, best.fitness_luts, "LUTs")
cheapest = result.best_efficiency()
print("least energy: ", cheapest.layer_widths, cheapest.bitstream_lengths, cheapest.fitness_luts, "LUTs")
```

```text
most accurate: [8, 8, 10] [128, 512, 128] 7278 LUTs
least energy:  [10] [32] 4660 LUTs
```

`result.pareto_front` holds every network that no other one beats in both accuracy and energy, and `result.summary()`
prints it. It is empty when nothing fits into the budget. That happens soon: 784 inputs, an image of 28 by 28 pixels,
need more than 40,000 LUTs even without a hidden layer. `best_accuracy()` and `best_efficiency()` return `None` then.

## Your own accuracy

Without a function of yours the search uses a formula that grows with the number of weights and the length of the
bitstreams. It knows nothing about your task. For a real accuracy, pass a function as `accuracy_fn` that builds, trains
and tests the network it gets, and returns the share of right answers. It reads the network from `layer_widths`,
`neuron_types`, `bitstream_lengths` and `delay_ranges`. Section 2 of [Tutorial 51](../tutorials/51_nas.md) has a
complete one.

The search calls it once for each network: `population_size` times for the first generation and at most as often again
for each further one. Test the network you choose on data that the function has not seen.

## The space

```python
space = SearchSpace(
    n_inputs=128,
    n_outputs=11,
    min_layers=1,
    max_layers=4,
    width_choices=[16, 32, 64, 128],
    neuron_choices=["StochasticLIFNeuron", "FixedPointLIFNeuron"],
    L_choices=[32, 64, 128, 256],
    delay_choices=[0, 1, 2, 4],
)
print(f"{space.space_size:,} networks")
```

```text
67,637,280 networks
```

The estimate counts every neuron as a LIF neuron and leaves delays out. Neuron models and delays are worth searching
only when your accuracy function uses them.

## Budgets

| Target | LUTs |
|--------|-----:|
| `ice40` | 7,680 |
| `ecp5` | 83,640 |
| `artix7` | 63,400 |
| `zynq` | 53,200 |

`max_luts` sets a budget of your own. A network over the budget never stands in the front, but the search may still
derive smaller ones from it.

## After the search

The search returns numbers, no hardware. [Tutorial 52](../tutorials/52_formal_equiv.md) shows how to prove that the LIF
neuron in Verilog does the same as its reference model; that check covers one neuron, not the network you chose.
