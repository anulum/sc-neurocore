# Energy Accounting

`EnergyAccountant` estimates the energy of a run from its spike counts. It multiplies synaptic
operations, membrane updates, spikes and weight reads of each layer by the costs of a
`HardwareCostModel`, in picojoules.

`HARDWARE_COSTS` holds five models: `loihi2`, `akida`, `fpga_ice40`, `fpga_artix7` and
`analog_28nm`. Their values are constants of the package, not measurements of a device; pass a
`HardwareCostModel` of your own for a target you have measured.

```python
from sc_neurocore.energy_accounting import EnergyAccountant

report = EnergyAccountant("loihi2").account(
    layer_names=["hidden", "output"],
    layer_sizes=[(784, 256), (256, 10)],
    spike_counts=[5000, 200],
    input_spike_counts=[12000, 5000],
    n_timesteps=100,
)
print(f"Total: {report.total_energy_nj:.1f} nJ")
```

```text
Total: 86217.3 nJ
```

See [Tutorial 72: Neural Energy Accounting](../tutorials/72_energy_accounting.md).

::: sc_neurocore.energy_accounting
    options:
      show_root_heading: true
