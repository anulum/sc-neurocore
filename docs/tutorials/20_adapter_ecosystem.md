<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Tutorial 20: Adapters

An adapter runs a model from another field step by step and gives its state as bitstreams, so that stochastic
layers can read it. All adapters have the same four methods:

| Method | What it does |
|--------|--------------|
| `encode(state)` | turns the state into bitstreams |
| `step_jax(dt, inputs)` | advances the model by `dt` and returns the new bitstreams |
| `decode(bitstreams)` | gives the observables of the model |
| `get_metrics()` | gives a few numbers to follow |

SC-NeuroCore has sixteen of them, one for each layer of the SCPN framework, in `sc_neurocore.adapters.holonomic`.
Each holds the equations of that framework for its layer. Their values, such as a coherence, are variables of the
model and no measurements.

The examples build on one another; run them in order. With JAX installed (`pip install "sc-neurocore[jax]"`) the
adapters compute with it, otherwise with NumPy.

## 1. The sixteen

`create_adapter` makes the adapter of a layer from its number:

```python
import numpy as np
from sc_neurocore.adapters.holonomic import create_adapter

for layer in range(1, 17):
    adapter = create_adapter(layer)
    bits = np.asarray(adapter.step_jax(dt=0.01))
    print(f"{type(adapter).__name__:28}{str(bits.shape):13}{', '.join(adapter.get_metrics())}")
```

```text
L1_QuantumAdapter           (1000, 1024) r1_global_coherence, avg_metabolic_pumping
L2_NeurochemicalAdapter     (4, 1024)    avg_field_potential, avg_field_velocity, system_coherence_r2
L3_GenomicAdapter           (100, 1024)  avg_p_spin, avg_v_bio, chromatin_coherence_r3
L4_CellularAdapter          (400, 1024)  order_parameter, avalanche_density
L5_OrganismalAdapter        (100, 1024)  hrv_coherence_r5, self_soliton_magnitude, emotional_valence
L6_PlanetaryAdapter         (100, 1024)  gaia_potential, percolation_index, schumann_phase
L7_SymbolicAdapter          (13, 1024)   routing_coherence, metatron_stability
L8_CosmicAdapter            (12, 1024)   clock_stability, pta_locking_index
L9_MemoryAdapter            (1024,)      holographic_overlap, imprint_density
L10_FirewallAdapter         (100, 1024)  avg_shielding_potential, topological_dissonance
L11_NoosphericAdapter       (100, 1024)  avg_polarization, noospheric_entropy, info_saturation
L12_GaianAdapter            (100, 1024)  eco_system_coherence, global_nutrient_flow, environmental_alignment
L13_SourceAdapter           (256, 1024)  vacuum_potential, fisher_information_metric
L14_TransdimensionalAdapter (11, 1024)   avg_brane_alignment, resonance_sharpness
L15_ConsiliumAdapter        (16, 1024)   gci_index, metric_entropy, optimizer_error
L16_MetaAdapter             (10, 1024)   director_will, system_entropy, veto_active
```

The bitstreams have one row for each node of the model and 1024 bits in a row; layer 9 returns a single row. The
class docstring and the module of each layer name its equations.

## 2. Drive one

Layer 7 has 13 nodes with a phase each. The input turns the phases, a decay pulls them back to zero, and a node gives
a one with the probability `(1 + cos(phase)) / 2`:

```python
adapter = create_adapter(7)
silent = np.zeros((13, 1024), dtype=np.uint8)
busy = np.ones((13, 1024), dtype=np.uint8)

for inputs, steps in ((busy, 300), (silent, 300), (silent, 3000)):
    for _ in range(steps):
        bits = adapter.step_jax(dt=0.01, inputs=inputs)
    print(f"mean cosine of the phases: {adapter.get_metrics()['metatron_stability']:.2f}, "
          f"share of ones: {np.asarray(bits).mean():.1f}")
```

```text
mean cosine of the phases: -0.85, share of ones: 0.1
mean cosine of the phases: -0.34, share of ones: 0.3
mean cosine of the phases: 1.00, share of ones: 1.0
```

`inputs` are the bitstreams of a neighbouring layer. When the number of rows differs, layer 7 gives every node the
mean of them; the others have rules of their own.

The adapters keep their state themselves. `encode` reads that state and not its argument, and `decode` of most layers
reads it too. To begin from other values, set the attributes of the adapter, here `node_phases`:

```python
adapter.node_phases = np.full(13, np.pi / 2)
print("share of ones at a quarter turn:", np.asarray(adapter.encode(None)).mean().round(1))
```

```text
share of ones at a quarter turn: 0.5
```

## 3. Write your own

```python
from sc_neurocore.adapters.base import BaseStochasticAdapter


class DecayAdapter(BaseStochasticAdapter):
    """A quantity that halves in every second, as a bitstream of 1000 bits."""

    def __init__(self, amount=1.0, seed=0):
        self.amount = amount
        self.rng = np.random.default_rng(seed)

    def encode(self, state):
        return (self.rng.random(1000) < state).astype(np.uint8)

    def step_jax(self, dt, inputs=None):
        self.amount *= 0.5**dt
        return self.encode(self.amount)

    def decode(self, bitstreams):
        return float(np.mean(bitstreams))

    def get_metrics(self):
        return {"amount": self.amount}


decay = DecayAdapter()
for _ in range(2):
    bits = decay.step_jax(dt=1.0)
    print(f"amount {decay.get_metrics()['amount']}, read from the bits {decay.decode(bits):.2f}")
```

```text
amount 0.5, read from the bits 0.47
amount 0.25, read from the bits 0.28
```

The name `step_jax` does not oblige you to use JAX.

## 4. Find adapters by name

The registry holds classes by name. Your own class gets a name with `register`:

```python
from sc_neurocore.utils.registry import registry

registry.register("adapter", "Decay")(DecayAdapter)
print(registry.get("adapter", "Decay") is DecayAdapter, registry.get("adapter", "L7_Symbolic").__name__)
print([name for name in registry.list("adapter") if not name.startswith("L")])
```

```text
True L7_SymbolicAdapter
['Decay', 'holonomic_dna_storage', 'holonomic_grn', 'holonomic_neuromodulation', 'neuroml', 'sonata', 'spikeinterface']
```

The names in small letters are six further classes. `neuroml`, `sonata` and `spikeinterface` read files or
recordings of other programs, and `holonomic_*` are three models outside the sixteen. None of these six has all four
methods above.

A package of yours can announce an adapter in its `pyproject.toml`:

```toml
[project.entry-points."sc_neurocore.adapters"]
Decay = "my_package.adapters:DecayAdapter"
```

Once the package is installed, `discover_adapters` finds the class and registers it:

```python
from sc_neurocore.utils.adapter_discovery import discover_adapters

found = discover_adapters()
print("neuroml" in found, len(found) >= 6)
```

```text
True True
```

It can be called again without harm. A class that cannot be imported, or whose name is taken, is left out with a
`RuntimeWarning` that names the package and the reason.

## Further reading

- [Adapters](../api/adapters.md) lists the classes and the inputs that layers 6, 9 and 13 accept.
- [Tutorial 29](29_spikeinterface_import.md) reads recorded spikes.
- `python benchmarks/adapter_benchmark.py` in a source checkout measures the time and the memory of each layer on your
  machine.
