<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 72: Neural Energy Accounting

`EnergyAccountant` turns spike counts into an energy estimate: it multiplies the number of
synaptic operations, membrane updates and spikes of each layer by a fixed cost per operation.
Tutorial 41 estimates from the architecture alone; this one needs the counts of a run.

The costs are constants of the package (`HARDWARE_COSTS`), not measurements of a chip or of
your design. Use the result to compare layers and variants of one network, not as a power
figure for a data sheet.

## Quick start

```python
from sc_neurocore.energy_accounting import EnergyAccountant

accountant = EnergyAccountant("loihi2")
report = accountant.account(
    layer_names=["hidden", "output"],
    layer_sizes=[(784, 256), (256, 10)],
    spike_counts=[5000, 200],
    input_spike_counts=[12000, 5000],
    n_timesteps=100,
)
print(report.summary())
print("largest:", report.dominant_layer)
```

```text
Energy Report [loihi2]: 86217.32 nJ total

  hidden: 84820420.0 pJ (98%) — 3072000 synops, 5000 spikes
  output: 1381300.0 pJ (2%) — 50000 synops, 200 spikes
  Routing: 15600.0 pJ
largest: hidden
```

`input_spike_counts` holds the spikes that enter each layer. Every one of them activates one
synapse per neuron of the layer, so the hidden layer performs 12000 · 256 synaptic operations.
Without this argument the accountant estimates the operations as output spikes times inputs and
sets `report.synops_estimated`; that estimate can be far from the true count.

## What is counted

For each layer, with the costs of the chosen model:

| Part | Count | Cost |
|------|-------|------|
| synaptic operations | input spikes · neurons | `synop_pj` |
| weight reads | input spikes · neurons | `memory_read_pj` |
| weight writes, only with `weight_writes` | weights that learning wrote | `memory_write_pj` |
| membrane updates | neurons · time steps | `membrane_update_pj` |
| spike generation | output spikes | `spike_generation_pj` |
| leakage, only with `dt_seconds` | neurons · time steps · `dt_seconds` | `leakage_pw_per_neuron` |

The report adds `routing_pj` once per output spike of the network. A silent layer therefore
still costs its membrane updates.

## Compare cost models

```python
from sc_neurocore.energy_accounting import EnergyAccountant

for name in ("loihi2", "akida", "fpga_ice40", "fpga_artix7", "analog_28nm"):
    report = EnergyAccountant(name).account(
        ["layer"], [(128, 64)], [1000], 100, input_spike_counts=[2000]
    )
    print(f"{name:12s} {report.total_energy_nj:8.1f} nJ")
```

```text
loihi2         3544.0 nJ
akida          1670.4 nJ
fpga_ice40     7714.5 nJ
fpga_artix7    4884.5 nJ
analog_28nm     270.5 nJ
```

## Use your own costs

Give the costs of your target when you have measured them:

```python
from sc_neurocore.energy_accounting import EnergyAccountant, HardwareCostModel

board = HardwareCostModel(
    name="my-board",
    synop_pj=12.0,
    membrane_update_pj=0.9,
    spike_generation_pj=0.4,
    memory_read_pj=2.5,
    routing_pj=0.7,
)
report = EnergyAccountant(board).account(
    ["layer"], [(128, 64)], [1000], 100, input_spike_counts=[2000]
)
print(f"{report.total_energy_nj:.2f} nJ")
```

```text
1862.86 nJ
```

## What to do with the result

When one layer dominates, reduce its synaptic operations first, because they and their weight
reads are the largest part: prune it ([Tutorial 44](44_model_compression.md)) or lower the rate of the
layer that feeds it.
