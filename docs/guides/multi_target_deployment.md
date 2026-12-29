<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->

# Multi-Target Deployment Guide

SC-NeuroCore describes 194 hardware profiles in 38 platform classes. This guide
follows one model from the portability score through target recommendation,
heterogeneous dispatch and multi-die floorplanning to the chiplet links. The
planning functions work on estimates from the equations and the profiles; none of
them measures a device.

---

## 1. Mathematical Formalism

### 1.1 Portability Score

The portability score measures how many hardware profiles can execute
a given neuron model without modification:

$$
S_{\text{port}} = \frac{|\{p \in \mathcal{P} : \text{compatible}(p, M)\}|}{|\mathcal{P}|} \times 100
$$

where $\mathcal{P}$ is the set of all profiles and $M$ is the model.

### 1.2 Target Recommendation Scoring

A profile outside the limits for clock frequency, word width or platform class is
left out. Every other target $t$ starts with 50 points and receives a bonus for
each property that holds:

$$
\text{score}(t) = 50 + \sum_{i} b_i \cdot \mathbb{1}[\text{property}_i(t, M)]
$$

The properties are a word width that suits the number of operations in the model
$M$, a DSP block, a clock above 500 MHz, a neuromorphic platform, and an edge
platform for a model with at most two state variables.

### 1.3 Multi-Die Bin Packing

Assigning neuron blocks to dies is a bin-packing problem: $n$ blocks of sizes
$s_1, \ldots, s_n$ go to $k$ dies of capacity $D$ with

$$
\sum_{i: \text{die}(i)=j} s_i \leq D \quad \text{for all } j.
$$

`plan_multi_die_floorplan()` uses first-fit decreasing: the largest block comes
first, and each block goes to the first die with room for it. A block that fits
nowhere goes to the last die, whose utilisation is then above 1.

### 1.4 Network Partitioning (Inter-Chip Bandwidth)

For a graph $G = (V, E)$ divided among $k$ chips, the number of connections
between chips is

$$
B_{\text{inter}} = \sum_{(u,v) \in E} \mathbb{1}[\text{chip}(u) \neq \text{chip}(v)].
$$

`optimize_network_topology()` lowers it with a greedy rule: each neuron goes to the
chip that already holds most of its targets and still has room. It compares the
result with a round-robin assignment.

### 1.5 UCIe Lanes

`map_ucie_protocol()` gives every block one lane for each 32 bits of its width,
rounded up, and multiplies the lanes by the stated bandwidth of a lane. Encoding
and protocol overhead are not subtracted.

---

## 2. Architecture

### 2.1 Deployment Decision Flow

```mermaid
flowchart TB
    A["SNN Model"] --> B["score_portability()"]
    B --> C["recommend_target()"]
    C --> D["score_supply_chain_risk()"]
    D --> E{"Multi-Target?"}
    E -->|"Single"| F["compile_to_verilog()"]
    E -->|"Multi"| G["compile_multi_target()"]
    G --> H["plan_heterogeneous_dispatch()"]
    H --> I["plan_multi_die_floorplan()"]
    I --> J["map_ucie_protocol()"]
    J --> K["optimize_network_topology()"]
    K --> L["Deploy"]
    F --> L

    style A fill:#e1f5fe
    style L fill:#e8f5e9
```

### 2.2 Multi-Target Compilation Stack

```text
┌──────────────────────────────────────────────────┐
│ Layer 1: Model Definition (equations)             │
├──────────────────────────────────────────────────┤
│ Layer 2: Portability Analysis + Target Selection  │
├──────────────────────────────────────────────────┤
│ Layer 3: Per-Target Compilation                   │
│   ├─ compile_to_verilog(target="artix7")         │
│   ├─ compile_to_verilog(target="loihi2")         │
│   └─ compile_to_verilog(target="asic_16")        │
├──────────────────────────────────────────────────┤
│ Layer 4: format_comparison_table()                │
├──────────────────────────────────────────────────┤
│ Layer 5: Deployment (constraints, drivers, SBOMs) │
└──────────────────────────────────────────────────┘
```

---

## 3. Supported Configurations

### 3.1 Platform Classes

The larger ones of the 38 classes:

| Class | Profiles | Examples |
|-------|:--------:|---------|
| `fpga` | 42 | Artix-7, Agilex, Speedster7t |
| `accelerator` | 34 | Instinct MI300X, Inferentia2 |
| `neuromorphic` | 14 | Akida 2, BrainScaleS-2 |
| `emerging` | 8 | PCM/ReRAM, CIM-SRAM |
| `risc_v_sovereign` | 5 | SiFive X280-AI, Veyron-V2 |
| `in_memory` | 5 | HBM-PIM, UPMEM PIM-DRAM |
| `edge_mcu` | 5 | MAX78000, RP2040 |
| `photonic` | 5 | SmartLight, PACE2 |
| `space_qualified` | 4 | RAD750, LEON5-FT |

The example counts the profiles of every class:

```python
from collections import Counter

from sc_neurocore.compiler.platforms import get_profile, list_profile_names

classes = Counter(get_profile(name).platform_class for name in list_profile_names())
print(f"{classes.total()} profiles in {len(classes)} classes")
print(classes.most_common(9))
```

```text
194 profiles in 38 classes
[('fpga', 42), ('accelerator', 34), ('neuromorphic', 14), ('emerging', 8), ('risc_v_sovereign', 5), ('in_memory', 5), ('edge_mcu', 5), ('photonic', 5), ('space_qualified', 4)]
```

### 3.2 Multi-Target Comparison Metrics

Pass a mapping from state names to Python right-hand-side expressions.
`compile_multi_target` and `compare_targets` share an operator count before
synthesis. Unary signs, powers and signs in literals add no binary operations.
Division has the same estimated cost as multiplication. A profile without
DSPs assigns the products a combined LUT cost of ⌊products × width² / 4⌋.
The total has a floor of one LUT. The line count is also a heuristic.
Use synthesis and timing reports to check the actual implementation.

| Metric | Unit | Source |
|--------|------|--------|
| Data width | bits | Profile |
| Estimated LUTs | count | One per bit per binary add or subtract, plus products without DSPs |
| Estimated DSPs | count | One per product on DSP profiles |
| Estimated FFs | count | One word per state plus one control word |
| Max frequency | MHz | Profile |
| Guard bits | count | Maximum of `compute_guard_bits()` over the equations |

---

## 4. Python API

### 4.1 Auto-Target Recommendation

```python
from sc_neurocore.compiler.intelligence import recommend_target

recs = recommend_target(
    {"v": "-(v - v_rest) / tau + I"},
    min_freq_mhz=100,
    max_data_width=16,
    top_n=3,
)
for r in recs:
    print(f"{r.profile_name:14s} score={r.score}")
```

```text
max78000       score=80.0
ainekko_rv     score=75.0
cerebras_wse3  score=75.0
```

### 4.2 Portability Scoring

```python
from sc_neurocore.compiler.intelligence import score_portability

# Simple LIF — runs on almost everything
s = score_portability({"v": "-(v - v_rest) / tau + I"})
print(f"Portable to {s.compatible_profiles}/{s.total_profiles} profiles")
print(f"Score: {s.score}/100")

# Complex model — may have blockers
s = score_portability({"v": "g*m*m*m*h + g*n*n*n*n"})
if s.blockers:
    print("Blockers:")
    for b in s.blockers:
        print(f"  ⚠️  {b}")
```

### 4.3 Multi-Target Compilation

```python
from sc_neurocore.compiler.deployment import (
    compile_multi_target,
    format_comparison_table,
)

equations = {'v': '-(v - E_L)/tau_m + I/C'}
results = compile_multi_target(
    equations,
    targets=["artix7", "ecp5", "ice40", "asic_16", "loihi2"],
    module_name="sc_lif",
)

table = format_comparison_table(results)
print("\n".join(table.splitlines()[:7]))
```

```text
| Target | Bits | Frac | DSPs | LUTs | FFs | Fmax | Guard | Overflow | Rounding |
|--------|-----:|-----:|-----:|-----:|----:|-----:|------:|----------|----------|
| artix7           |   18 |    9 |    2 |   36 |  36 |  450 |     2 | saturate | truncate |
| ecp5             |   18 |    9 |    2 |   36 |  36 |  400 |     2 | saturate | truncate |
| ice40            |   16 |    8 |    2 |   32 |  32 |  270 |     2 | saturate | truncate |
| asic_16          |   16 |    8 |    0 |  160 |  32 |  N/A |     2 | saturate | nearest  |
| loihi2           |   24 |   12 |    0 |  336 |  48 |  N/A |     2 | wrap     | truncate |
```

### 4.4 Heterogeneous Dispatch

```python
from sc_neurocore.compiler.intelligence import plan_heterogeneous_dispatch

plan = plan_heterogeneous_dispatch(
    {"v": "-(v)/tau + I", "u": "a*(b*v - u)", "w": "c*(v - w)"},
    ["artix7", "rp2040"],
    neuron_count=1000,
    time_constants={"v": 1.0, "u": 50.0, "w": 100.0},
)
for backend, variables in plan.backends.items():
    print(f"{backend}: {variables}, {plan.total_neurons_per_backend[backend]} neurons")
for barrier in plan.sync_barriers:
    print(barrier)
```

```text
artix7: ['v', 'u'], 500 neurons
rp2040: ['w'], 500 neurons
sync_artix7_to_rp2040: barrier after timestep update
```

With time constants the first backend receives the fastest variables. Without them
the variables go to the backends one after another in the order of the equations.

### 4.5 Multi-Die Floorplanning

```python
from sc_neurocore.compiler.intelligence import plan_multi_die_floorplan

result = plan_multi_die_floorplan(
    blocks={
        "visual_cortex": 800,
        "auditory_cortex": 600,
        "motor_cortex": 400,
        "prefrontal": 500,
        "cerebellum": 900,
        "hippocampus": 300,
    },
    die_capacity=1000,
    num_dies=4,
)
for block, die in result.die_assignment.items():
    print(f"  {block:20s} → Die {die}")
print(f"\nDie utilisation:")
for die, util in result.die_utilization.items():
    print(f"  Die {die}: {util:.0%}")
```

### 4.6 UCIe Chiplet Protocol Mapping

```python
from sc_neurocore.compiler.intelligence import map_ucie_protocol

mapping = map_ucie_protocol(
    {"visual_cortex": 256, "motor_cortex": 128, "prefrontal": 64},
    lane_bandwidth_gbps=32.0,
    protocol_version="UCIe 2.0",
)
for block, lanes in mapping.lanes.items():
    print(f"  {block}: {lanes} UCIe lanes")
print(f"Total: {mapping.total_bandwidth_gbps} Gbps")
```

### 4.7 Network Topology Optimisation

```python
from sc_neurocore.compiler.intelligence import optimize_network_topology

result = optimize_network_topology(
    adjacency={
        0: [1, 2],
        1: [0, 2, 3],
        2: [0, 1, 3],
        3: [1, 2, 4],
        4: [3, 5],
        5: [4],
    },
    num_chips=2,
)
print(result.chip_assignment)
print(f"{result.inter_chip_spikes} connections between the chips")
print(f"Bandwidth reduction: {result.bandwidth_reduction:.1%}")
```

```text
{0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1}
4 connections between the chips
Bandwidth reduction: 60.0%
```

### 4.8 Supply Chain Risk Assessment

```python
from sc_neurocore.compiler.intelligence import score_supply_chain_risk

for target in ["artix7", "loihi2", "bae_rad750_sq", "tsmc_cim_n7"]:
    risk = score_supply_chain_risk(target)
    print(f"{target:14s} {risk.risk_score:4.0f}/100")
```

```text
artix7           10/100
loihi2           10/100
bae_rad750_sq    15/100
tsmc_cim_n7      35/100
```

The score rests on built-in assumptions about the vendor and the platform class.
It is a first comparison and no legal or commercial assessment.

### 4.9 Partial Reconfiguration

```python
from sc_neurocore.compiler.intelligence import plan_partial_reconfiguration

plan = plan_partial_reconfiguration(
    {"v": "-(v)/tau + I", "u": "a*(b*v - u)", "w": "c*(v - w)"},
    max_regions=2,
    time_slots=2,
)
print(plan.partitions[0])
for step in plan.schedule:
    print(step)
```

```text
{'region_0': ['v', 'w'], 'region_1': ['u']}
slot_0: load bitstream_0, activate 2 region(s)
slot_1: load bitstream_1, activate 2 region(s)
```

---

## 5. CLI Usage

### 5.1 Multi-Target Compilation

```bash
python -c "
from sc_neurocore.compiler.deployment import compile_multi_target, format_comparison_table

equations = {'v': '-(v - E_L)/tau_m + I/C'}
results = compile_multi_target(equations, ['artix7', 'ecp5', 'ice40'], 'sc_lif')
print(format_comparison_table(results))
"
```

### 5.2 Portability Check

```bash
python -c "
from sc_neurocore.compiler.intelligence import score_portability
s = score_portability({'v': '-(v)/tau + I'})
print(f'Portable: {s.compatible_profiles}/{s.total_profiles} ({s.score}/100)')
"
```

---

## 6. Component Inventory

`generate_sbom()` returns a short internal inventory. It is not a schema-validated
SBOM and no regulatory document.

```python
from sc_neurocore.compiler.intelligence import generate_sbom

for target in ["artix7", "loihi2", "sifive_x280_ai"]:
    sbom = generate_sbom("sc_cortex", target)
    print(f"{target}: {sbom.total_components} components, spec_compliant={sbom.spec_compliant}")
```

```text
artix7: 3 components, spec_compliant=False
loihi2: 3 components, spec_compliant=False
sifive_x280_ai: 3 components, spec_compliant=False
```

---

## 7. Test Suite and Verification

### 7.1 Multi-Target Compilation Test

```bash
python -c "
from sc_neurocore.compiler.deployment import compile_multi_target

equations = {'v': '-(v - E_L)/tau_m + I/C'}
results = compile_multi_target(equations, ['artix7', 'ecp5', 'ice40'], 'sc_lif')
assert len(results) == 3
for r in results:
    assert r.verilog_lines > 0
    print(f'{r.target}: {r.verilog_lines} estimated lines, {r.estimated_luts} LUTs — PASS')
"
```

### 7.2 Portability Score Test

```bash
python -c "
from sc_neurocore.compiler.intelligence import score_portability

s = score_portability({'v': '-(v)/tau + I'})
assert s.score > 50  # LIF is very portable
assert s.compatible_profiles > 100
print(f'Portability: {s.score}/100 — PASS')
"
```

### 7.3 Target Recommendation Test

```bash
python -c "
from sc_neurocore.compiler.intelligence import recommend_target

recs = recommend_target({'v': '-(v)/tau + I'}, min_freq_mhz=200, top_n=3)
assert len(recs) == 3
assert all(r.score > 0 for r in recs)
print(f'Top recommendation: {recs[0].profile_name} (score={recs[0].score}) — PASS')
"
```

### 7.4 Comparison Table Format Test

```bash
python -c "
from sc_neurocore.compiler.deployment import compile_multi_target, format_comparison_table

equations = {'v': '-(v - E_L)/tau_m + I/C'}
results = compile_multi_target(equations, ['artix7', 'ice40'], 'sc_lif')
table = format_comparison_table(results)
assert 'artix7' in table
assert 'ice40' in table
print('Comparison table: PASS')
"
```

### 7.5 E2E Pipeline Test

```bash
python -m pytest tests/e2e/test_e2e_pipeline*.py -v -k "multi_target"
```

### 7.6 Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| Zero compatible targets | Model too complex | Simplify equations or widen constraints |
| Unbalanced die mapping | Uneven block sizes | Split large blocks |
| High inter-chip bandwidth | Poor partitioning | Use `optimize_network_topology()` |
| Missing profile | Custom hardware | Use `from_constraints()` in extensibility |

---

### 7.7 Digital Twin Generation

```python
from sc_neurocore.compiler.intelligence import generate_digital_twin

twin = generate_digital_twin("sc_cortex", equations, "artix7")
# Deploy twin alongside hardware — compare on every cycle
```

### 7.8 Memory Map Generation

```python
from sc_neurocore.compiler.intelligence import generate_memory_map

mmap = generate_memory_map(
    "sc_cortex",
    {"v": "expr", "u": "expr", "I_syn": "expr"},
    num_neurons=4096,
    data_width=16,
    base_address=0x4000_0000,
)
print(f"Address space: {mmap.total_bytes:,} bytes")
for e in mmap.entries[:5]:
    print(f"  0x{e['address']:08X}: {e['name']} ({e['width']}b)")
```

### 7.9 Complete Deployment Workflow

```text
┌─────────────────────────────────────────────────┐
│  1. score_portability()             — §48       │
│  2. recommend_target()              — §34       │
│  3. score_supply_chain_risk()       — §36       │
│  4. estimate_carbon_footprint()     — §45       │
│  5. plan_heterogeneous_dispatch()   — §33       │
│  6. plan_multi_die_floorplan()      — §54       │
│  7. map_ucie_protocol()             — §64       │
│  8. optimize_network_topology()     — §41       │
│  9. generate_memory_map()           — §47       │
│ 10. generate_power_intent()         — §44       │
│ 11. generate_sbom()                 — §61       │
│ 12. generate_digital_twin()         — §63       │
│ 13. generate_compilation_report()   — §59       │
└─────────────────────────────────────────────────┘
```

---

## References

1. **UCIe specification:**
   UCIe Consortium. "Universal Chiplet Interconnect Express
   Specification." v1.1, 2023.

2. **Bin-packing algorithms:**
   Coffman, E.G. *et al.* "Bin Packing Approximation Algorithms:
   Survey and Classification." *Handbook of Combinatorial
   Optimization*, Springer, 2013.

3. **Heterogeneous SNN deployment:**
   Davies, M. *et al.* "Loihi: A Neuromorphic Manycore Processor
   with On-Chip Learning." *IEEE Micro*, 38(1), 2018.

---

## Further Reading

- [Compiler Intelligence Guide](compiler_intelligence.md) — all 67 features
- [Hardware Profiles Guide](hardware_profiles.md) — all 194 profiles
- [Research Platforms Guide](research_platforms.md) — 38 platform classes
- [Platform Extensibility Guide](platform_extensibility.md) — TOML + hook + from_constraints
- [Verification & Debug Guide](verification_debug.md) — 14 V&V features
- [Carbon & Sustainability Guide](carbon_sustainability.md) — ESG features
- [RISC-V Integration Guide](riscv_integration.md) — SoC driver generation
