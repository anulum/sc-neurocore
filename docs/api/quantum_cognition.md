<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Quantum cognition API reference -->

# Quantum Cognition API Reference

**Module:** `sc_neurocore.quantum_cognition` — Tier: experimental
**Source:** `src/sc_neurocore/quantum_cognition/`
**Status:** experimental research tooling.  Hardware validation requires explicit physical inputs and live IBM execution; simulator artefacts are not hardware evidence.

This page covers the **quantum cognition layer** — an experimental subpackage for Fisher-Posner inspired spin dynamics, ATP-gated LIF coupling, radical-pair singlet-yield calculations, and explicit simulator or IBM Quantum dispatch.

> **Warning:** This module implements speculative neuroscience.  The Fisher-Posner hypothesis (Fisher 2015) is not experimentally confirmed.  Results should not be interpreted as validated quantum biology.

---

## 1. Mathematical Formalism

### 1.1 Spin Hamiltonian

`SpinPoolMPS.evolve_exact()` builds the two-spin coupling Hamiltonian directly:

$$
H = 2\pi \sum_{i,j,a,b} A_{ij}^{ab} S_i^a S_j^b
$$

where each `SpinCouplingTensor.tensor_mhz` supplies the explicit 3×3 coupling tensor in MHz.  The dense exact path applies `exp(-iHt)` and then converts the result back to MPS only if the configured `bond_dim` can represent the state without truncation.

### 1.2 Hybrid LIF Coupling

The hybrid neuron couples ATP state to a classical membrane equation:

$$
\frac{dV_m}{dt} = \frac{-(V_m - V_{\mathrm{rest}}) + I_{\mathrm{in}} + I_{\mathrm{pump}}}{\tau_m}
$$

where the pump current depends on quantum efficiency $\eta$:

$$
I_{\mathrm{pump}} = (\eta - 0.5) \cdot 2 \cdot \text{ATP}_{\mathrm{level}}
$$

### 1.3 Measurement and ATP Efficiency

`apply_measurement()` performs projective Born-rule measurement at one site.  `get_local_atp_efficiency()` returns the adjacent two-site singlet probability:

$$
\eta(s) = \text{Tr}(\rho_{s,s+1} P_{\text{singlet}})
$$

The returned value is clipped only to the physical probability interval `[0, 1]`.  The telemetry `entanglement_map` is not a physics multiplier.

### 1.4 Spiking Condition

Spike emission requires both voltage threshold crossing AND sufficient metabolic energy:

$$
\text{spike} \iff V_m \geq V_{\text{th}} \;\wedge\; \text{ATP} \geq \text{ATP}_{\text{consumption}}
$$

When ATP is depleted, the neuron experiences *metabolic failure* — it cannot fire despite suprathreshold voltage.

---

## 2. Public Surface

The table lists selected symbols and the modules that define them. Import
`SpinCouplingTensor`, `QuantumCognitionLayerMetadata` and `HAS_PENNYLANE`
from their respective modules.

| Symbol | Source file | Role |
|--------|-------------|------|
| `SpinPoolMPS` | `spin_pool.py` | Pure-state MPS spin storage with bounded exact Hamiltonian evolution |
| `SpinCouplingTensor` | `spin_pool.py` | Explicit two-site 3×3 coupling tensor in MHz |
| `HybridFisherPosnerLIF` | `fisher_posner.py` | LIF neuron coupled to a spin pair |
| `HybridFisherPosnerLIFNeuron` | `fisher_posner.py` | Population model for a shared spin pool |
| `RadicalPairModel` | `radical_pair.py` | Density-matrix radical-pair singlet-yield model |
| `RadicalPairParams` | `radical_pair.py` | Radical-pair rates, lifetime, exchange, and hyperfine tensors |
| `FisherPosnerQuantumBridge` | `bridge_adapter.py` | PennyLane, explicit Aer, IBM Quantum, or emulated bridge |
| `QuantumStudioHook` | `studio_hook.py` | Telemetry hook for SNN Visual Studio |
| `QuantumCognitionLayerMetadata` | `studio_hook.py` | Frozen dataclass for layer metadata |
| `ContentChunk` | `content_indexer.py` | Indexed text chunk with provenance metadata |
| `GOTMBrain` | `gotm_brain.py` | Self-learning brain composing quantum cognition + LLM |
| `GOTMWatcher` | `fs_watcher.py` | Indexes new and changed files of a folder as they appear |
| `HAS_PENNYLANE` | `bridge_adapter.py` | `bool` — was PennyLane importable? |

Install: `pip install sc-neurocore[quantum-cognition]`

This extra is research-grade and opt-in. It inherits the `[quantum]`
dependency set, including Qiskit and PennyLane, adds `watchdog` for the native
file events of `GOTMWatcher`, and is not part of the default wheel install. Use the emulated backend for deterministic local development;
use PennyLane, Aer, or IBM Quantum backends only when the experiment explicitly
requires those optional runtimes and records the corresponding provenance.

---

## 3. `SpinPoolMPS` — Non-local spin storage

`SpinPoolMPS` stores a pure MPS state for spin-1/2 nuclei.  It starts in `|00...0>`.  Thermal mixed states are not represented by random phases; use the density-matrix radical-pair path for finite-temperature calculations.

### 3.1 Constructor

```python
SpinPoolMPS(
    n_sites: int = 8,
    bond_dim: int = 16,
    correlation_length: float = 2.0,
    update_rate: float = 0.1,
    seed: int | None = 42,
)
```

- `n_sites` — number of ³¹P nuclear spin sites
- `bond_dim` — nominal MPS bond dimension (reserved for future full tensor network)
- `correlation_length` — telemetry scale for derived map summaries
- `update_rate` — telemetry update scale
- `seed` — random generator seed for Born-rule measurement sampling

Raises `ValueError` for `n_sites < 1`, `bond_dim < 1`, `correlation_length ≤ 0`, or `update_rate ∉ (0, 1]`.

One site is enough to prepare a state and measure that spin. A singlet requires
two adjacent sites. For a one-site pool, `get_local_atp_efficiency(0)` and
`to_scpn_payload()` raise `IndexError` and leave the state unchanged.

When you restore a pool with `set_state()`, the site count, tensor chain
and diagnostic map must fit the receiving pool. The loader checks the
dimensions before replacing the current state. For example, a two-site
pool refuses a checkpoint that contains only one site tensor.

### 3.2 Methods

| Method | Signature | Description |
|--------|-----------|-------------|
| `to_statevector` | `(*, max_sites: int = 16) → np.ndarray` | Exact full-state extraction for bounded systems |
| `set_statevector` | `(statevector, *, atol=1e-12) → None` | Load a state only if MPS conversion needs no truncation |
| `evolve_exact` | `(couplings: list[SpinCouplingTensor], time_us: float, *, max_sites=12) → None` | Exact dense Hamiltonian evolution |
| `apply_measurement` | `(site_idx: int, intensity: float = 1.0) → None` | Born-rule projective measurement |
| `get_local_atp_efficiency` | `(site_idx: int) → float` | Adjacent two-site singlet probability $\eta(s) \in [0, 1]$ |
| `get_status` | `() → dict` | Summary for telemetry (n_sites, avg/max/min entanglement, count) |
| `get_state` | `() → dict` | Full state for checkpointing |
| `set_state` | `(state: dict) → None` | Restore from checkpoint |
| `reset` | `() → None` | Reset to uniform entanglement |
| `to_scpn_payload` | `() → dict` | Produce SCPNDatastream-compatible metadata dict |

### 3.3 Key Properties

- `tensors: list[np.ndarray]` — MPS tensors `A[left, physical, right]`
- `entanglement_map: np.ndarray` — telemetry, shape `(n_sites,)`, sums to 1.0
- `P_singlet_2site: np.ndarray` — two-site singlet projection operator, shape `(4, 4)`

### 3.4 Exact Evolution Example

```python
import numpy as np
from sc_neurocore.quantum_cognition.spin_pool import SpinCouplingTensor, SpinPoolMPS

pool = SpinPoolMPS(n_sites=2, bond_dim=4)
pool.evolve_exact(
    [SpinCouplingTensor(0, 1, np.eye(3))],
    time_us=0.25,
)
```

Non-adjacent dynamics must be expressed through explicit coupling tensors.  The event-driven cortical layer does not invent distance-kernel physics.

---

## 4. `HybridFisherPosnerLIF` — Quantum-metabolic neuron

### 4.1 Constructor

```python
HybridFisherPosnerLIF(
    neuron_id: int,
    spin_pool: SpinPoolMPS,
    dt: float = 1.0,
    v_rest: float = -70.0,
    v_threshold: float = -50.0,
    v_reset: float = -70.0,
    tau_m: float = 20.0,
    atp_initial: float = 1.0,
    atp_consumption: float = 0.05,
    atp_basal_regeneration: float = 0.001,
)
```

Both `HybridFisherPosnerLIF` and the population model `HybridFisherPosnerLIFNeuron`
require at least two sites for the pump current. A one-site pool raises
`ValueError` at construction. The last site pairs with its left neighbour.

`neuron_id` must be an integer site index in the provided `spin_pool`.
The constructor rejects booleans and non-integer aliases. Voltage parameters and input
currents must be finite, `dt` and `tau_m` must be strictly positive,
`atp_initial` must be in `[0, 1]`, `atp_consumption` must be in `(0, 1]`,
and `atp_basal_regeneration` must be non-negative. Invalid `step(I_in)` calls
fail before membrane voltage, ATP, counters, or spin-pool measurements mutate.

### 4.2 `step` — integrate one timestep

```python
def step(self, I_in: float) -> tuple[float, bool]:
```

Returns `(Vm, is_spiking)`.  The step pipeline:

1. **ATP regeneration** — quantum efficiency $\eta$ determines regeneration rate
2. **Pump current** — $I_{\text{pump}} = (\eta - 0.5) \cdot 2 \cdot \text{ATP}$
3. **LIF integration** — forward Euler with external + pump current
4. **Spike decision** — threshold + metabolic gate

On successful spike, calls `spin_pool.apply_measurement(neuron_id, 1.0)` creating bidirectional quantum-classical feedback.

### 4.3 The methods a population calls

| Method | sc-neurocore protocol |
|--------|----------------------|
| `step(current)` | The population model returns 0 or 1. The direct neuron returns voltage and a spike flag. |
| `get_state()` | Both return voltage, ATP level and counters |
| `reset_state()` / `reset()` | Both restore the initial neuron state |

### 4.4 Telemetry Counters

Read these keys from `get_state()` on either model.

- `total_spikes` counts action potentials.
- `metabolic_failures` counts threshold crossings blocked by ATP depletion.
- `total_steps` counts integration steps since the last reset.

---

## 5. `RadicalPairModel` — Density-Matrix Singlet Yield

`RadicalPairModel` computes radical-pair singlet yield from an explicit Hamiltonian over two electron spins and a finite nuclear bath.

```python
model = RadicalPairModel.from_hyperfine_tensors(
    tensors_1=[A1, A2, A3],
    tensors_2=[B1, B2, B3],
    exchange_j=1.0,
    recombination_rate=0.1,
    lifetime_us=100.0,
)
yield_s = model.singlet_yield(b_local=0.0)
```

The yield is integrated as:

$$
\Phi_S = k \int_0^T e^{-kt} \operatorname{Tr}[P_S \rho(t)]\,dt.
$$

Dense exact evolution is limited to small nuclear baths and raises for unsupported sizes instead of switching to a scalar proxy.  Nonzero `entanglement_boost` arguments are rejected.

---

## 6. `FisherPosnerQuantumBridge` — QPU interface

### 6.1 Constructor

```python
FisherPosnerQuantumBridge(
    n_qubits: int,
    backend: str = "auto",
    seed: int | None = None,
)
```

`seed` fixes the random phases from which an optimisation starts.  A name that is not in the table is refused.

Backend selection:

| `backend` | Behaviour |
|-----------|-----------|
| `"auto"` | PennyLane if available, else emulated |
| `"pennylane"` | Requires PennyLane; raises `ImportError` if absent |
| `"ibm_aer"` | Explicit local Aer simulator path |
| `"ibm_qiskit"` | Requires `SC_NEUROCORE_IBM_TOKEN`, `QISKIT_IBM_TOKEN`, or `IBM_QUANTUM_TOKEN`; never falls back to a simulator |
| `"emulated"` | Exact computation with NumPy; no external dependencies and no phase optimisation |

The environment gives the settings of `"ibm_qiskit"`: beside the token the channel (`SC_NEUROCORE_IBM_CHANNEL`, `ibm_cloud` when unset) and the instance (`SC_NEUROCORE_IBM_CRN` or `SC_NEUROCORE_IBM_INSTANCE`).  With the channel `local` the client simulates a model of a real device with its noise and needs no account and no token.  The metadata then say `"hardware": False`.

### 6.2 `execute_non_local_sync`

```python
def execute_non_local_sync(
    self, entangle_pairs: list[tuple[int, int]]
) -> np.ndarray:
```

Creates Bell pairs (H + CNOT) for specified qubit pairs and returns PauliZ expectations.  Entangled qubits yield `⟨Z⟩ = 0`.

The gates act one pair after the other, so pairs may share qubits; undoing an entanglement brings `⟨Z⟩` back to 1 or -1.  PennyLane and the emulation give the same exact values, Aer and IBM Quantum the means of 4096 shots.  A pair must name two different qubits of the bridge.

### 6.3 `optimize_phases`

```python
def optimize_phases(
    self,
    target_coherence: float,
    learning_rate: float = 0.05,
    n_steps: int = 1,
    initial_phases: np.ndarray | None = None,
) -> np.ndarray | None:
```

Gradient-based optimisation of the phases of all qubits via PennyLane autograd.  The coherence of a qubit is its PauliX expectation, so the target lies from -1 to 1.  The steps start from `initial_phases`, or from random phases when none are given.  Returns `None` on every backend but PennyLane.

**Fixed regression:** The prototype used `float()` around the cost function, which broke PennyLane's `ArrayBox` autograd tracing.  The current implementation removes the cast, allowing gradients to flow correctly through `qml.RZ` rotations.

### 6.4 `apply_orchestrator_bias`

```python
def apply_orchestrator_bias(
    self,
    global_phases: np.ndarray,
    target_coherence: float,
    learning_rate: float = 0.2,
) -> np.ndarray | None:
```

Accepts phase vectors from `scpn_phase_orchestrator.adapters.quantum_control_bridge.QuantumControlBridge.export_artifact()` and uses them as initial conditions for local gradient descent.

### 6.5 `execute_posner_circuit`

```python
def execute_posner_circuit(self, shots: int = 4096, **posner_kwargs) -> dict[str, int]:
```

Runs the 8-qubit radical-pair circuit of `tools/verify_ibm_heron.py` on `"ibm_aer"` or `"ibm_qiskit"` and returns the counts of its bitstrings.  The source checkout holds the tool, the wheel does not: elsewhere the caller makes a module of that name importable.  The import path stays as it is.  The keywords go to `build_posner_circuit()`, among them the hyperfine tensors `hf1` and `hf2`, which have no default.

### 6.6 Cross-Repo Integration Points

| SC-NEUROCORE method | External consumer |
|---------------------|-------------------|
| `to_qpu_artifact_metadata()` | `scpn_neurocore.bridge.QPUBridgeArtifact` schema v1 |
| `apply_orchestrator_bias()` | PO `QuantumControlBridge.export_artifact()` format |
| `execute_non_local_sync()` | QC `bridge/snn_adapter.py` entangle-pairs pattern |

---

## 7. `QuantumStudioHook` — Telemetry

### 7.1 Constructor

```python
QuantumStudioHook(
    spin_pool: SpinPoolMPS,
    bridge: FisherPosnerQuantumBridge,
)
```

### 7.2 Methods

| Method | Returns | Description |
|--------|---------|-------------|
| `get_layer_metadata()` | `QuantumCognitionLayerMetadata` | Frozen dataclass for UI layer panel |
| `get_layer_metadata_dict()` | `dict` | JSON-serialisable version |
| `get_realtime_data()` | `dict` | Streaming entanglement map + ATP efficiencies |
| `get_entanglement_snapshot()` | `dict` | Timestamped archive/stream snapshot with status summary |
| `to_json_event()` | `str` | Compact single-line JSON event for NDJSON or SSE bridges |

The layer metadata is available even for a single spin. The other three
methods report ATP efficiency, so each raises `IndexError` if the pool
has no adjacent pair.

### 7.3 `QuantumCognitionLayerMetadata` Dataclass

```python
@dataclass(frozen=True)
class QuantumCognitionLayerMetadata:
    layer_name: str = "Quantum Cognition (Fisher-Posner)"
    status: str = "stable"
    avg_entanglement: float = 0.0
    n_sites: int = 0
    color: str = "#00f2ff"
    node_style: str = "glow"
```

---

## 7. Polyglot Acceleration Kernels

The Python spin-pool path is the publication reference for `get_local_atp_efficiency()` because it computes the two-site singlet RDM.  Rust, Mojo, and Julia are benchmark telemetry kernels; they do not infer ATP efficiency from the telemetry map.

| Language | File | ATP measurement |
|----------|------|-----------------|
| Python | `spin_pool.py` | Computes the singlet probability for two adjacent sites |
| Mojo | `spin_pool.mojo` | Reports telemetry only |
| Rust | `spin_pool.rs` | Returns an error for ATP efficiency |
| Julia | `spin_pool.jl` | Raises an error for ATP efficiency |

### 7.1 Mojo Kernel — `QuantumSpinChainMPS`

```mojo
struct QuantumSpinChainMPS:
    var sites: Int
    var bond_dim: Int
    var entanglement_map: List[Float64]

    fn __init__(out self, sites: Int, bond_dim: Int)
    fn apply_measurement(mut self, site_idx: Int, intensity: Float64)
    fn get_local_atp_telemetry(self, site_idx: Int) -> Float64
    fn apply_phase_shift(mut self, phi: Float64)
    fn get_avg_entanglement(self) -> Float64
    fn reset(mut self)
```

**Fixed from prototype:** Replaced deprecated `from tensor import Tensor` with `List[Float64]`, `inout self` → `out self` / `mut self`, `import math` → `import std.math`.

### 7.2 Rust Kernel — `QuantumSpinChainMPS`

```rust
pub struct QuantumSpinChainMPS {
    pub sites: usize,
    pub bond_dim: usize,
    pub correlation_length: f64,
    pub update_rate: f64,
    pub entanglement_map: Vec<f64>,
    pub measurement_count: u64,
}

impl QuantumSpinChainMPS {
    pub fn new(sites: usize, bond_dim: usize) -> Self;
    pub fn apply_measurement(&mut self, site_idx: usize, intensity: f64);
    pub fn get_local_atp_efficiency(&self, site_idx: usize) -> Result<f64, &'static str>;
    pub fn get_local_atp_telemetry(&self, site_idx: usize) -> f64;
    pub fn apply_phase_shift(&mut self, phi: f64);
    pub fn get_avg_entanglement(&self) -> f64;
    pub fn reset(&mut self);
}
```

### 7.3 Julia Kernel — `QuantumSpinPoolAccel`

```julia
module QuantumSpinPoolAccel
    apply_measurement!(entanglement_map, site_idx, intensity, ξ, α)
    get_local_atp_efficiency(entanglement_map, site_idx) -> error
    get_local_atp_telemetry(entanglement_map, site_idx) -> Float64
    apply_phase_shift!(entanglement_map, phi)
    get_avg_entanglement(entanglement_map) -> Float64
    benchmark_spin_chain(sites, n_steps) -> Float64
end
```

### 7.4 API Parity Matrix

| Operation | Python | Mojo | Rust | Julia |
|-----------|:------:|:----:|:----:|:-----:|
| Init (uniform map) | ✅ | ✅ | ✅ | ✅ |
| apply_measurement | ✅ | ✅ | ✅ | ✅ |
| get_local_atp_efficiency | ✅ | — | fail-closed | fail-closed |
| get_local_atp_telemetry | — | ✅ | ✅ | ✅ |
| apply_phase_shift | — | ✅ | ✅ | ✅ |
| Normalisation | ✅ | ✅ | ✅ | ✅ |
| Reset | ✅ | ✅ | ✅ | — |
| State serialisation | ✅ | — | — | — |
| SCPN payload | ✅ | — | — | — |

---

## 8. Pipeline Wiring

| Surface | How it's wired | Verifier |
|---------|---------------|----------|
| `from sc_neurocore.quantum_cognition import SpinPoolMPS, HybridFisherPosnerLIF` | The package exports the pool and the neuron | `tests/test_quantum_cognition_package_import.py::TestPackageImport` |
| `pip install sc-neurocore[quantum-cognition]` | Pulls `[quantum]` (Qiskit + PennyLane) and `watchdog` | `pyproject.toml`, `[project.optional-dependencies]` |
| `FisherPosnerQuantumBridge(backend="auto")` | Falls back to emulated without PennyLane | `test_an_installation_without_the_packages` |
| `HybridFisherPosnerLIF.step()` → `spin_pool.apply_measurement()` | A spike measures one spin of the pair | `test_spike_projects_a_prepared_pair` |
| `FisherPosnerQuantumBridge.to_qpu_artifact_metadata()` | Dict compatible with QPUBridgeArtifact | `test_the_metadata_names_the_backend_that_ran` |
| Singlet probability at a distant pair | Supply a coupling tensor to `evolve_exact()` | `test_explicit_hamiltonian_changes_distal_observable` |

### 8.1 Cross-Repo Integration Map

```text
SC-NEUROCORE                    SCPN-QUANTUM-CONTROL         SCPN-PHASE-ORCHESTRATOR
─────────────                   ────────────────────         ───────────────────────
quantum_cognition/              bridge/snn_adapter.py        adapters/neurocore_bridge.py
├─ SpinPoolMPS                  ├─ ArcaneNeuronBridge        ├─ NeurocoreBridge
├─ HybridFisherPosnerLIF          │  imports ArcaneNeuron      │  imports StochasticLIF
├─ FisherPosnerQuantumBridge    bridge/orchestrator_adapter   adapters/quantum_control_bridge
│  ├─ to_qpu_artifact_metadata  ├─ PhaseOrchestratorAdapter  ├─ QuantumControlBridge
│  └─ apply_orchestrator_bias   └─ UPDEPhaseArtifact         └─ import_artifact/export_artifact
├─ QuantumStudioHook
├─ content_indexer.py           (reads all 26 GOTM repos)
│  ├─ ContentChunk
│  ├─ index_gotm_repo()
│  └─ embed_chunks()
└─ gotm_brain.py                (composes all above)
   ├─ GOTMBrain                 ←── optional llm module on the caller's path
   └─ LearningStep
```

No cross-repo code changes were required — the existing bridges already support the data contracts used by quantum_cognition.

---

## 8B. CLI SNN Stimuli

Both `learn` and `daemon` take `--n-neurons` from 2 upwards, with a default of 32.
They reject a smaller count before opening a saved state. To write SNN stimulus
records for the pages of a repository, use

```bash
python -m sc_neurocore.quantum_cognition learn /path/to/repo --snn-dir ./snn_stimuli
```

There is no built-in default root. Set `SC_NEUROCORE_GOTM_ROOT` to your
collection, or pass the path to `learn` directly; without either the command
refuses rather than reading whatever tree it happens to be in. The stimulus
directory is derived from that root; without a root and without `--snn-dir` no
stimulus is written:

- `$SC_NEUROCORE_GOTM_ROOT`
- `$SC_NEUROCORE_GOTM_ROOT/04_ARCANE_SAPIENCE/snn_stimuli`

`learn` takes the chunks of the highest weight first. `daemon` draws the chunks of
each cycle in a random order that follows from `--seed`, so that its cycles reach
the whole collection. Both go on from the state file when there is one.

To stop `daemon`, press Ctrl+C or send SIGTERM. The daemon finishes the current
cycle, writes its stimulus records and tries to save the state before it logs
the signal. During a pause it checks for a stop request once a second.
If you launch it with pipes, keep reading both standard output and standard
error until it exits. A full pipe can hold up the current write even after
the daemon receives the signal.

| Status | Meaning |
|--------|---------|
| 0 | The command did its work; for `daemon`, after SIGINT or SIGTERM and with the last state saved. |
| 1 | The state could not be written, the collection disappeared during learning, or `status` found no readable state. |
| 2 | An argument is out of range, there is no collection, or the state file belongs to another brain. |

Every emitted `qc_*.json` stimulus uses the fleet memory-write schema:

| Field | Meaning |
|-------|---------|
| `content` | Human-readable learning-step summary, prefixed with `QC step <n>`. |
| `project` | Fixed uppercase project slug: `SC-NEUROCORE`. |
| `actor` | Controlled producer role: `system`. |
| `timestamp` | Unix timestamp in whole seconds from the writing process. |
| `entities` | Stable linking entities: `SC-NEUROCORE`, `quantum_cognition`. |
| `kind` | Event classification, currently `event`. |
| `source_ref` | Producing code surface: `sc_neurocore.quantum_cognition.__main__:_emit_snn_stimulus`. |

The stimulus writer no longer emits the legacy `text` or `source` aliases.

---

## 8A. `ContentChunk` & Content Indexer

### 8A.1 `ContentChunk` Dataclass

```python
@dataclass
class ContentChunk:
    repo_name: str        # e.g. "SC-NEUROCORE"
    file_path: str        # relative path within repo
    chunk_index: int      # sequential index within file
    text: str             # raw text content (~2000 chars)
    content_type: str     # "docstring" | "comment" | "markdown" | "code" | "metadata"
    weight: float         # priority weight (markdown=1.2, python=1.0, etc.)
    sha256: str           # auto-computed, 16-char hex provenance hash
```

### 8A.2 `index_gotm_repo`

```python
def index_gotm_repo(
    repo_path: str | Path,
    repo_name: str | None = None,
) -> list[ContentChunk]:
```

Walks a repository tree, extracts content from 13 supported file types (`.py`, `.md`, `.rs`, `.jl`, `.mojo`, `.go`, `.toml`, `.yaml`, `.yml`, `.json`, `.sv`, `.v`, `.lean`), skips `__pycache__`, `.git`, `build`, etc.  Returns chunks sorted by weight (descending).

### 8A.3 `embed_chunks`

```python
def embed_chunks(
    chunks: list[ContentChunk],
    n_dims: int = 32,
    seed: int = 42,
) -> np.ndarray:  # shape (len(chunks), n_dims)
```

Deterministic, offline embedding — no neural model required.  Feature dimensions:

| Dims | Feature | Source |
|------|---------|--------|
| 0–25 | Character frequency (a–z) | Statistical |
| 26 | Text length (log scale) | Statistical |
| 27 | Vocabulary richness | unique/total words |
| 28 | Content weight | From file type |
| 29 | Content type encoding | docstring=0.9 … metadata=0.3 |
| 30–31 | Hash-derived features | SHA-256 deterministic |

Adapts gracefully when `n_dims < 32` — only populates available dimensions.

### 8A.4 `GOTMWatcher`

```python
watcher = GOTMWatcher("pages", debounce_s=5.0, poll_interval_s=10.0)
watcher.start()
...
chunks = watcher.get_chunks()  # list[ContentChunk], empty when nothing changed
watcher.stop()
```

A background thread indexes every new, changed or renamed file of a folder that
`index_gotm_repo` would read, and keeps the chunks until `get_chunks` takes them.

- **Backends.** With `watchdog` installed the watcher receives native file
  events. Without it, or where the system refuses them, for example because the
  limit of watches is reached, it logs a warning and walks the folder every
  `poll_interval_s` seconds. `use_polling=True` asks for the walk, for network
  and foreign file systems that send no events.
- **`debounce_s`.** Two readings of one file lie at least this far apart. A
  change in between is indexed when the time is over, so the last version always
  arrives. The first reading of a file does not wait.
- **A slow reader.** The queue holds 1,000 chunks. When it is full the watcher
  waits; after `stop` and `start` it indexes the file it was at once more, so
  some of its chunks can arrive twice.
- **What is reported.** Only changes after `start`. Read the files that lay
  there before with `index_gotm_repo`.

---

## 8B. `GOTMBrain` — Self-Learning System

### 8B.1 Constructor

```python
GOTMBrain(
    n_neurons: int = 32,
    bridge_backend: str = "emulated",
    seed: int | None = 42,
    llm_endpoint: Any = None,
)
```

Each of the `n_neurons` Fisher-Posner neurons gets one site in a shared `SpinPoolMPS`.
Construction raises `ValueError` for fewer than two neurons. The
`FisherPosnerQuantumBridge` uses emulation by default for deterministic runs.
Select `"pennylane"`, `"ibm_aer"`, or `"ibm_qiskit"` to use one of those backends.

### 8B.2 Learning Loop

```python
# Single step
step = brain.learn_step(chunk, vector) -> LearningStep

# Full repository
steps = brain.learn_from_repo("/path/to/repo", max_chunks=50) -> list[LearningStep]

# Other chunks at each call, in an order that follows from the seed
steps = brain.learn_from_repo("/path/to/repo", max_chunks=50, shuffle=True)
```

The loop:

1. `get_llm_guidance(chunk.summary)` → FOCUS / EXPLORE / STABILIZE; without an explicit local LLM endpoint it deterministically returns STABILIZE
2. `process_content(vector, directive)` → spike indices; on PennyLane also one step of the bridge phases towards the target coherence of the directive, from where the step before ended
3. Spikes feed back into SpinPoolMPS via `apply_measurement()`

### 8B.3 Directive Mapping

| Directive | Target coherence | Learning rate | Behaviour |
|-----------|:----------------:|:------------:|-----------|
| FOCUS | 0.8 | 0.2 | Deep engagement with content |
| EXPLORE | 0.4 | 0.05 | Broad, shallow scanning |
| STABILIZE | 0.6 | 0.1 | Consolidation (default fallback) |

#### Choose guidance on the caller's path

The Python brain looks for a module named `llm` on the interpreter's existing
search path. Set the path before importing the brain. Naming a collection
with `SC_NEUROCORE_GOTM_ROOT` does not load code from it. The command
`python -m sc_neurocore.quantum_cognition learn` creates `Endpoint(model=...)`
only when given `--model`. In Python pass the endpoint as `llm_endpoint`.

For a local exercise, use the source checkout's
`examples/quantum_guidance/llm.py`. It compares the prompt with labelled
passages on the CPU and needs no model server. Start a fresh interpreter
from the checkout with `PYTHONPATH=examples/quantum_guidance:src` on Unix
or `$env:PYTHONPATH = "examples/quantum_guidance;src"` in PowerShell.
Run the following in that interpreter.

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from llm import Endpoint
from sc_neurocore.quantum_cognition import GOTMBrain

with TemporaryDirectory() as folder:
    model = Path(folder) / "passages.json"
    passages = {
        "focus": "A polynomial proof uses unique factorisation.",
        "explore": "Neurons exchange signals in a spin pool.",
        "stabilize": "Resting energy returns to equilibrium.",
    }
    model.write_text(json.dumps(passages), encoding="utf-8")
    brain = GOTMBrain(n_neurons=4, llm_endpoint=Endpoint(model=str(model)))
    assert brain.get_llm_guidance("A proof by factorisation") == "FOCUS"
    assert brain.get_llm_guidance("Signals between neurons") == "EXPLORE"
    assert brain.get_llm_guidance("Acoustics") == "STABILIZE"
```

For a command-line run, keep the UTF-8 JSON file outside the directory to
learn from and pass its path to `--model`. Use at least two labels with
non-empty texts. The example reads the file once per endpoint. It embeds
the prompt and passages together with `embed_tfidf` and compares the
normalised vectors by dot product. A unique positive match gives the first
word of its label. A tie or no overlap gives an empty reply. The example
uses the indexer's English tokenisation and a small vocabulary. Common
words in the prompt can change the ranking. Use distinct subject terms.

A caller can supply a different `llm` module with `Endpoint` and
`chat(prompt, *, endpoint, system, temperature, max_tokens)`. The brain
includes up to 500 characters of the supplied context in its prompt.
`learn_step` supplies the chunk summary, which spans at most 200 characters.
The brain uppercases the first word of the reply and trims `.,:;` from
its edges. Missing endpoints, unrecognised words, empty replies and
adapter errors all give `STABILIZE`. Only adapter errors produce a warning.
The saved history records the chosen directive and target coherence. The
dashboard shows up to ten directives from the visible part of the spike raster.

### 8B.4 State Inspection

| Method | Returns | Description |
|--------|---------|-------------|
| `get_learning_state()` | dict | Full state: n_neurons, total_spikes, ATP, entanglement, pool_state, and `bridge_coherence`, the mean coherence of the bridge phases (`None` without PennyLane) |
| `get_history()` | list[dict] | All `LearningStep` records as JSON dicts |
| `save_state(path)` | None | Write the whole state as JSON; the file before stays until the new one is complete |
| `load_state(path)` | None | Restore neurons, spin pool, bridge phases and history; a state with another number of neurons is refused |
| `reset()` | None | Clear neurons, pool, bridge phases, and history |

---

## 9. Verification Notes

The focused Python tests cover initialisation, validation, projective measurement, exact coupling evolution, ATP gating, backend selection, and radical-pair density-matrix behaviour.  IBM hardware evidence is intentionally separate from simulator tests and requires explicit hyperfine tensors plus a live token.

---

## 10. Known Issues & Follow-ups

### 10.1 Cross-language benchmark (P2)

The Mojo, Rust, and Julia kernels exist but have not been benchmarked against the Python reference for wall-clock comparison.  The Mojo `benchmark_spin_chain` function and Rust `pub fn benchmark_spin_chain` are ready; a benchmark driver script is needed to time all 4 backends on identical workloads.

### 10.2 Larger Exact Spin Evolution (P3)

`SpinPoolMPS` has an exact dense Hamiltonian path for bounded systems.  Larger Posner-scale sweeps need a validated sparse or tensor-network evolution path before they can replace the dense reference.

### 10.3 GOTM Brain integration (P3 — experimental separate project)

`GOTMBrain` is an experimental research surface for local content indexing and
local guidance-loop learning traces.  It is not hardware validation evidence,
not a biological claim, and not a production decision system.  Future
self-learning brain promotion remains gated on explicit hardware-validation
evidence, reproducible run packs, and separate public release criteria.

### 10.4 Population integration

Use the registered model name `HybridFisherPosnerLIFNeuron`. The number of
neurons and the number of sites are separate parameters. All instances with
the same pool size in the process share that pool and take its sites in turn.

```python
import numpy as np
from sc_neurocore.network import Population

population = Population(model="HybridFisherPosnerLIFNeuron", n=2, params={"n_sites": 2})
spikes = population.step_all(np.array([0.0, 500.0]))
np.testing.assert_array_equal(spikes, [0, 1])
```

---

## 11. Example Usage

### 11.1 A spike measures one spin of a singlet

The smallest pool that can drive the neuron holds a pair. Prepare a singlet
and drive the neuron at site 0 past threshold. The spike measures that spin.
Either possible outcome leaves a product state with singlet probability ½.
At the end of the chain, site 1 reads the same pair as site 0.

```python
import numpy as np
from sc_neurocore.quantum_cognition import HybridFisherPosnerLIF, SpinPoolMPS

pool = SpinPoolMPS(n_sites=2)
pool.set_statevector(np.array([0, 1, -1, 0], dtype=np.complex128) / np.sqrt(2))
neuron = HybridFisherPosnerLIF(0, pool)
before = pool.get_local_atp_efficiency(1)
voltage, fired = neuron.step(500.0)
after = pool.get_local_atp_efficiency(1)

assert fired and neuron.get_state()["total_spikes"] == 1
np.testing.assert_allclose([before, after], [1.0, 0.5])
```

### 11.2 Quantum Bridge with PennyLane

```python
from sc_neurocore.quantum_cognition import FisherPosnerQuantumBridge

bridge = FisherPosnerQuantumBridge(4, backend="auto")
print(f"Backend: {bridge.backend}")

# Create Bell pairs
expectations = bridge.execute_non_local_sync([(0, 1), (2, 3)])
print(f"PauliZ expectations: {expectations}")

# Optimise phases (PennyLane only)
params = bridge.optimize_phases(target_coherence=0.8, n_steps=10)
if params is not None:
    print(f"Optimised phases: {params}")
```

### 11.3 Studio Telemetry

```python
from sc_neurocore.quantum_cognition import (
    SpinPoolMPS, FisherPosnerQuantumBridge, QuantumStudioHook,
)

pool = SpinPoolMPS(n_sites=4)
bridge = FisherPosnerQuantumBridge(4, backend="emulated")
hook = QuantumStudioHook(pool, bridge)

# Layer metadata for UI
meta = hook.get_layer_metadata_dict()
print(meta["layer_name"])     # "Quantum Cognition (Fisher-Posner)"
print(meta["visual_config"])  # {"color": "#00f2ff", "node_style": "glow"}

# Streaming data for live graphs
data = hook.get_realtime_data()
print(data["entanglement_map"])   # [0.25, 0.25, 0.25, 0.25]
# The initial state |0000> has no singlet component on any adjacent pair.
assert data["atp_efficiencies"] == [0.0, 0.0, 0.0, 0.0]

# Single-line telemetry event for NDJSON/SSE transport
event = hook.to_json_event("quantum_snapshot")
assert "\n" not in event
```

---

## 12. Tests

```bash
PYTHONPATH=src python -m pytest -q tests/test_quantum_cognition/ \
    tests/test_quantum_cognition_*.py tests/test_gotm_brain_*.py
```

| Test files under `tests/` | What they check |
|----------------------------|-----------------|
| `test_quantum_cognition/test_spin_pool.py` | State preparation, measurement of one spin, singlet probability, checkpoints and payloads |
| `test_quantum_cognition/test_fisher_posner_hybrid_fisher_posner_lif*.py` | Minimum pool size, site allocation, spike feedback, population calls and reset |
| `test_quantum_cognition_non_locality.py` | Explicit coupling and the separate telemetry map |
| `test_quantum_cognition_fisher_posner_quantum_bridge.py` | Backend selection, synchronisation and validation |
| `test_quantum_cognition_quantum_studio_hook.py` | Layer metadata, snapshots and JSON events |
| `test_quantum_cognition_package_import.py` | Public imports |
| `test_gotm_brain_*.py` | Content indexing, embeddings, learning steps and persistence |
| `test_quantum_cognition_command_line.py` | Argument checks, learning, saved state and daemon shutdown |

---

## 13. Physical Validity

The quantum cognition API remains experimental. Its molecular-input lane is backed by
first-principles ORCA 6.1.1 calculations on the neutral Posner cluster
Ca<sub>9</sub>(PO<sub>4</sub>)<sub>6</sub> (B3LYP-D3BJ/def2-TZVP, RIJCOSX, VeryTightSCF,
DefGrid3). Every value below is extracted by deterministic parsers with source-file
SHA-256 provenance. None of them is yet a runtime model constant.

Status as of 2026-09-14:

| Structure | Evidence | Status |
|---|---|---|
| Dry neutral cluster | Converged geometry, −9954.022370 Eh, dipole 10.39 D; harmonic frequencies (111 modes, 30.87–1304.09 cm⁻¹, no imaginary mode, reproduced independently from the Hessian); ³¹P/⁴³Ca NMR shielding and five ³¹P–³¹P J couplings | Validated local minimum at this level of theory. It is a less compact C1 arrangement, not the S6 structure used in earlier Posner spin models (RMSD 1.49 Å); its J couplings are not yet computed with a coupling-optimised basis and are not comparable with published S6 values |
| Cation radical (+1, doublet) | g-tensor (g<sub>iso</sub> 2.0438) and ³¹P/⁴³Ca hyperfine couplings on the dry geometry | Single point; oxidised-radical evidence, not neutral NMR evidence |
| Six-water hydrated cluster | Reoptimisation along the dominant imaginary mode of an earlier unconverged geometry, then frequencies with no imaginary mode (G −10412.63318503 Eh) | Validated local minimum at this level of theory |
| Neutral dimer | Earlier dimer and hydration optimisations stopped at their iteration limits without converging; their energies, the counterpoise-corrected interaction energy of −193.28 kcal/mol (earlier reported as a binding estimate; it omits the monomer deformation terms), and the solvent and functional cross-checks computed on them are no longer used as evidence. Mode-following reoptimisation from both sides of the remaining soft mode converged to one structure (aligned RMSD 0.0067 Å) | Converged stationary point; frequency validation pending |

Consequences for users of this module:

- No dimer binding energy is published. A binding value will be reported only after the
  dimer frequency check shows no imaginary mode, followed by counterpoise correction and
  monomer-deformation terms.
- Hydration NMR on an unoptimised six-water placement is recorded as environment
  sensitivity only.
- Runtime constants, uncertainty propagation and IBM hardware claims stay gated until
  the dimer is validated and the constants are injected from the extracted records.

---

## 14. References

Theoretical basis:

- Fisher, M. P. A. "Quantum cognition: The possibility of processing with nuclear spins in the brain." *Annals of Physics* 362, 593–602 (2015). doi:10.1016/j.aop.2015.08.020
- Swift, M. W. *et al.* "Posner molecules: from atomic structure to nuclear spins." *Phys. Chem. Chem. Phys.* 20, 12373–12380 (2018).
- Weingarten, C. P. *et al.* "A new spin on neural processing: Quantum cognition." *Front. Hum. Neurosci.* 10, 541 (2016).

Neuron model basis:

- Gerstner, W. & Kistler, W. M. *Spiking Neuron Models.* Cambridge University Press (2002).

Cross-repo references:

- SCPN-QUANTUM-CONTROL NB26-28: FIM alone synchronises at K=0, λ ≥ 8
- SCPN-QUANTUM-CONTROL NB19: autonomic → cortical directional bias = 1.36

Related public surfaces:

- Quantum hardware layer: [`api/quantum.md`](quantum.md) (if exists)
- Network integration: [`api/network.md`](network.md)
- IBM hardware claims remain gated on ORCA-derived molecular inputs and live
  backend calibration/run evidence; internal verification notes are intentionally
  not linked from public API pages.

---

## 15. Auto-rendered API

::: sc_neurocore.quantum_cognition
    options:
      show_root_heading: true
      show_source: true
      members:
        - SpinPoolMPS
        - HybridFisherPosnerLIF
        - FisherPosnerQuantumBridge
        - QuantumStudioHook
        - QuantumCognitionLayerMetadata
