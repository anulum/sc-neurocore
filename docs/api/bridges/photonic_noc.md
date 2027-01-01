# Photonic Network-on-Chip Bridge

**Module:** `sc_neurocore.bridges.photonic_noc`
**Source:** `src/sc_neurocore/bridges/photonic_noc.py`

A research-tier estimate in pure Python (`__tier__ = "research"`). The constants
for silicon photonic loss and index are literature values, not measurements of a
specific tape-out.

This page covers one of three speculative hardware bridges. The
sister bridges live at:

- DNA strand displacement: [`api/bridges/dna_mapper.md`](dna_mapper.md)
- D-Wave / Ising annealing: [`api/bridges/quantum_annealing.md`](quantum_annealing.md)

---

## 1. What this bridge does

Compiles an SC neural network's **adjacency matrix** into a
photonic network-on-chip (NoC) specification:

```text
SC Network adjacency  →  Waveguide Router  →  MZI Compiler  →  Power Budget
       (NxN)               (Manhattan path)    (gate cascade)    (loss + margin)
                                  ↓                  ↓
                            Topology layout      WDM channels
```

The output is a `PhotonicCircuitDesign` data class with a JSON exporter. There is
no layout export (§8.2).

This bridge does **not** simulate end-to-end SC bitstream computation
in the optical domain. It produces a layout + power-budget analysis;
verifying that the layout actually performs the SC computation
faithfully would require a physical layer simulator (Lumerical FDTD,
Ansys, Synopsys OptSim) or a tape-out.

---

## 2. Public surface

`sc_neurocore.bridges` re-exports from `photonic_noc.py`:

| Symbol | Type | Role |
|--------|------|------|
| `WaveguideType` | `Enum` | `STRIP`, `RIB`, `SLOT` |
| `WaveguideSegment` | dataclass | One source→target waveguide path |
| `MZIGate` | dataclass | Mach–Zehnder interferometer SC gate |
| `WDMChannel` | dataclass | Wavelength-division-multiplex channel |
| `PhotonicCircuitDesign` | dataclass | Complete design output |
| `WaveguideRouter` | class | Manhattan-routing engine |
| `MZICompiler` | class | SC operation → MZI cascade |
| `WDMAssigner` | class | Per-signal wavelength assignment |
| `PowerBudgetAnalyzer` | class | Loss and power margin of each path |
| `SCToPhotonic` | class | Top-level orchestrator |
| `ThermalPhaseShifter` | class | Thermo-optic phase model |
| `CrosstalkAnalyzer` | class | Crosstalk from the number of neighbouring channels |
| `export_photonic_json` | function | Design → JSON file |
| `visualize_photonic` | function | Design → text summary |

Module-level constants (silicon photonic defaults at 1550 nm
telecom band):

| Constant | Value | Source |
|----------|------:|--------|
| `_C_VACUUM` | `2.998e8 m/s` | physical |
| `_SI_REFRACTIVE_INDEX` | `3.48` | silicon at 1550 nm |
| `_WAVEGUIDE_LOSS_DB_CM` | `2.0 dB/cm` | typical Si photonic |
| `_SPLITTER_LOSS_DB` | `0.3 dB` | per Y-junction |
| `_MZI_INSERTION_LOSS_DB` | `0.5 dB` | per MZI stage |
| `_CROSSING_LOSS_DB` | `0.08 dB` | per waveguide crossing |
| `_DETECTOR_SENSITIVITY_DBM` | `-20.0 dBm` | minimum detectable |
| `_LASER_POWER_DBM` | `0.0 dBm` | on-chip source |

They are not a specific process design kit: a real tape-out needs the
foundry's values. The compiler uses the losses and the two power levels;
`_C_VACUUM` and `_SI_REFRACTIVE_INDEX` enter no result.

---

## 3. Top-level orchestrator: `SCToPhotonic`

```pyi
# sc_neurocore.bridges.photonic_noc
class SCToPhotonic:
    def __init__(
        self,
        pitch_um: float = 250.0,
        arm_length_um: float = 200.0,
        max_channels: int = 96,
    ) -> None: ...
    def compile(
        self,
        adjacency: np.ndarray,
        node_labels: list[str] | None = None,
        gate_specs: list[Dict[str, Any]] | None = None,
        name: str = "sc_photonic",
    ) -> PhotonicCircuitDesign: ...
```

The compile pipeline:

1. Route waveguides via `WaveguideRouter.route(adjacency)`.
2. Compile MZI gates via `MZICompiler` — one auto-generated MZI
   (`MUL`) for every node that a weight reaches from another node, or an
   explicit list via `gate_specs`.
3. Assign WDM channels via `WDMAssigner.assign(labels)`.
4. Estimate area as `(grid * pitch_um) ** 2` where
   `grid = ceil(sqrt(N))`.

Returns a `PhotonicCircuitDesign` with the routed waveguides, MZI
list, WDM channel table, and area estimate. `routing_table` stays empty.

---

## 4. Component classes

### 4.1 `WaveguideRouter`

Places node `i` at row `i // grid`, column `i % grid` of a square mesh and creates
one `WaveguideSegment` for each pair of nodes that a weight connects in either
direction:

- `length_um` — Manhattan distance × `pitch_um`
- `n_crossings` — Manhattan distance − 1
- `loss_db` — length × `loss_db_per_cm` plus 0.08 dB for each crossing

`route(adjacency, node_labels=None) -> list[WaveguideSegment]` ignores the labels.

### 4.2 `MZICompiler`

Maps an operation to a phase shift:

| Operation | Phase shift |
|-----------|-------------|
| `AND`, `MUL` | π/2 |
| `OR`, `ADD` | π/4 |
| `NOT` | π |
| `THRESHOLD` | π/3 |

- `compile_gate(gate_type, input_ports, output_port, gate_id="") -> MZIGate`
- `compile_network(gates) -> list[MZIGate]` — each entry has the keys `type`,
  `inputs` and `output`

Upper and lower case count as the same name. Another name raises `ValueError`.

### 4.3 `WDMAssigner`

Signal `i` gets the wavelength `1550.0 + i * channel_spacing_nm`; the default spacing is
0.8 nm (100 GHz DWDM) and the bandwidth is half of it.

- `assign(signal_names, power_dbm=0.0) -> list[WDMChannel]`

`assign` raises `ValueError` for more signals than `max_channels`, 96 by default. That is
the count of the ITU-T G.694.1 C-band grid at 50 GHz; at 0.8 nm the C-band holds only
about 44 channels, so choose the cap for your band. `max_channels=0` removes it.

### 4.4 `PowerBudgetAnalyzer`

`analyze(design, laser_power_dbm=0.0, detector_sensitivity_dbm=-20.0)` adds, for each
signal, the loss of dividing the light at its source, of its waveguide and of the gate
that reads it at its target. Weights in both directions between two nodes are two signals
on one waveguide. A node with $k$ targets divides its light in $\lceil \log_2 k \rceil$
stages of Y-junctions, and each stage costs 3.01 dB for the division and 0.3 dB for the
junction. The result holds:

- `paths` — for each signal the losses, `received_power_dbm`, `margin_db` and `passed`
- `worst_margin_db`, `n_failed`, `n_paths` and the two power levels

It computes no optical signal-to-noise ratio.

### 4.5 `ThermalPhaseShifter`

`power_for_phase(phase_rad, wavelength_nm=1550.0)` returns the heater power in mW from the
heater length (100 µm), the thermo-optic coefficient of silicon (1.86e-4 K⁻¹) and the
thermal resistance (10 K/mW): 2.08 mW for π/2, 4.17 mW for π. `analyze_design(design)` sums it
over the gates. The model has no thermal time constant.

### 4.6 `CrosstalkAnalyzer`

`analyze(channels)` adds for each channel the power that leaks from the neighbours closer
than three bandwidths. `crosstalk_db` is relative to the channel's own power: with $n$
neighbours as strong as the channel it is `adjacent_xt_db + 10·log10(n)` dB, and
`adjacent_xt_db` is −25 by default. `osnr_db` is the same distance seen from the signal. The
result holds `per_channel`, `worst_xt_db` and `n_channels`. A channel without such a neighbour
receives no crosstalk: its `crosstalk_db` and `osnr_db` are `None`, and `worst_xt_db` is `None`
when no channel has a neighbour. No filter shape enters, and the caller compares the value with
a limit.

---

## 5. Performance

Point measurements with one random undirected graph each at p = 0.1 (Intel i5-11600K):

| N | `compile` | `PowerBudgetAnalyzer.analyze` | Waveguides | MZI | Area (mm²) |
|---:|---------:|------------------------------:|-----------:|----:|-----------:|
| 10 | 0.2 ms | 0.03 ms | 4 | 7 | 1.00 |
| 50 | 1.9 ms | 1.0 ms | 124 | 50 | 4.00 |
| 96 | 5.7 ms | 7.4 ms | 449 | 96 | 6.25 |

`compile` visits every pair of nodes; `analyze` visits every gate and every waveguide once.

---

## 6. Pipeline wiring

| Surface | How it's wired | Verifier |
|---------|---------------|----------|
| `from sc_neurocore.bridges import SCToPhotonic, ...` | re-exports in `bridges/__init__.py` | `tests/test_bridges/test_photonic_noc_contracts.py` |
| `SCToPhotonic.compile` → `WaveguideRouter.route` → `MZICompiler` → `WDMAssigner.assign` | direct method calls | `tests/test_bridges/test_photonic_noc_sc_to_photonic.py` |
| `PowerBudgetAnalyzer.analyze` reads `design.waveguides` and `design.mzi_gates` | direct field access | `tests/test_bridges/test_photonic_noc_power_budget_analyzer.py` |

`SCToPhotonic` does not read a `sc_neurocore.network.Network`: the caller passes the
connectivity matrix.

---

## 7. Tests

```bash
PYTHONPATH=src python3 -m pytest tests/test_bridges/test_photonic_noc_*.py -q
```

The files cover the data classes, routing on small graphs, the phase map, the channel cap,
the power budget, the crosstalk count, the heater model, the JSON and text output and
`SCToPhotonic.compile`. No test compares a result with a photonic simulator or with a
measured circuit.

---

## 8. Known limits

### 8.1 No process design kit

The module-level constants cannot be set through the API, except the waveguide loss
(`WaveguideRouter`) and the power levels (`PowerBudgetAnalyzer`).

### 8.2 No layout export

`export_photonic_json` is the only file output; there is no GDSII file.

### 8.3 No physical-layer simulation

The bridge does not check that the interferometers perform the intended SC computation in
the optical domain. That would need an electromagnetic or eigenmode simulation of each
interferometer, a comparison of the bit errors with the SC reference and an analysis of
process variation.

### 8.4 `WaveguideRouter` uses Manhattan distance only

Routing assumes a 2-D mesh; there are no 3-D or via topologies.

### 8.5 One channel for each node

`SCToPhotonic.compile` gives every node a wavelength of its own. A matrix with more nodes than
`max_channels`, 96 unless given, raises `ValueError`. `SCToPhotonic(max_channels=0)` removes the
limit; the wavelengths then leave the C-band, which the design does not check.

---

## 9. References

Photonic NoC and SC computing in optics:

- Shastri B. J. *et al.* "Photonics for Artificial Intelligence and
  Neuromorphic Computing." *Nature Photonics* 15:102-114 (2021).
  Survey of MZI-based photonic neural network architectures.
- Shen Y. *et al.* "Deep learning with coherent nanophotonic
  circuits." *Nature Photonics* 11:441-446 (2017). The
  MZI-cascade-as-matrix-multiplier paper.
- Tait A. N. *et al.* "Neuromorphic photonic networks using silicon
  photonic weight banks." *Sci Rep* 7:7430 (2017). WDM-based
  weight banks, the basis for `WDMAssigner`.
- Bogaerts W. *et al.* "Programmable photonic circuits." *Nature*
  586:207-216 (2020). Survey of MZI-cascade programmability.

Silicon photonic process and constants:

- Bogaerts W., Chrostowski L. "Silicon Photonics Circuit Design:
  Methods, Tools and Challenges." *Laser Photonics Rev* 12(4):
  1700237 (2018). Source for `_WAVEGUIDE_LOSS_DB_CM`,
  `_MZI_INSERTION_LOSS_DB` typical values.
- Mashanovich G. Z. *et al.* "Low-loss silicon waveguides for the
  mid-infrared." *Optics Express* 19(8):7112-7119 (2011). The
  `_SI_REFRACTIVE_INDEX = 3.48` figure at 1550 nm.

Internal:

- Bridges sister: [`api/bridges/dna_mapper.md`](dna_mapper.md)
- Bridges package overview: see `bridges/__init__.py` docstring
- Network connectivity (input to `compile`): [`api/network.md`](../network.md)

---

## 10. Auto-rendered API

::: sc_neurocore.bridges.photonic_noc
    options:
      show_root_heading: true
      show_source: true
      members:
        - WaveguideType
        - WaveguideSegment
        - MZIGate
        - WDMChannel
        - PhotonicCircuitDesign
        - WaveguideRouter
        - MZICompiler
        - WDMAssigner
        - PowerBudgetAnalyzer
        - SCToPhotonic
        - ThermalPhaseShifter
        - CrosstalkAnalyzer
        - export_photonic_json
        - visualize_photonic
