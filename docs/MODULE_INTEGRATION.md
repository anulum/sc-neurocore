<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2027 Miroslav Šotek. All rights reserved.
© Code 2020–2027 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SC-NeuroCore — Where the larger modules live and what to start with
-->

# Module Reference

This page lists the larger modules of the library, where their source and tests are, and the classes to start with.
It says what a module is for, not how far it is proven: the [system map](architecture/SYSTEM_MAP.md) and the page of
each module name the evidence. `tests/test_docs_module_reference.py` holds the paths and the class names to the
repository.

## Safety and testing

### safety_cert

Organises safety evidence: requirements, failure modes, proofs and their files.

- **Source:** `src/sc_neurocore/safety_cert/`
- **Tests:** `tests/test_safety_cert/`
- **Start with:**
  - `Requirement` and `TraceabilityMatrix`: links from requirements to implementation and verification
  - `FailureMode`, `FMEDA` and `ReliabilityMetrics`: arithmetic over the failure rates and the coverage that you supply
  - `FormalProperty` and `FormalProofCertificate`: proof records with a hash over every field
  - `CertificationGenerator` and `CertificationPackage`: assembly of the package, which refuses missing evidence
  - `EvidenceItem` and `EvidenceBag`: SHA-256 manifests and their check on disk

The module organises evidence. It grants no certification, approval or conformity.

### fault_injection

Injects faults into bitstreams and measures the damage.

- **Source:** `src/sc_neurocore/fault_injection/`
- **Tests:** `tests/test_fault_injection/`
- **Start with:**
  - `FaultInjector`: applies a fault model to a bitstream
  - `FaultModel`: the kinds of fault
  - `RadiationProfile`: typical bit error rates of radiation environments
  - `ResilienceBenchmark`: repeated trials with error statistics

## Hardware generation

### asic_flow

Writes the scripts of an ASIC flow for Yosys and OpenROAD.

- **Source:** `src/sc_neurocore/asic_flow/`
- **Tests:** `tests/test_asic_flow/`
- **Start with:**
  - `PDKConfig` and `OpenSourcePDKResolver`: process design kits, with SKY130 and GF180 found on disk
  - `ASICFlowGenerator` and `ASICFlowBundle`: the complete set of scripts and its manifest
  - `SynthesisGenerator`, `FloorplanGenerator` and `PlaceRouteGenerator`: the scripts of single steps
  - `SignoffGenerator`, `MultiCornerAnalysis` and `OCVConfig`: sign-off scripts and their conditions
  - `TapeOutChecklist`: the state of readiness, derived from the evidence

### uvm_gen

Writes a UVM test bench for an RTL module. Verilator has compiled and run such benches; no simulator of a vendor has yet.

- **Source:** `src/sc_neurocore/uvm_gen/`
- **Tests:** `tests/test_uvm_gen/`
- **Start with:**
  - `UVMGenerator`: writes the test bench
  - `RTLModule`: the module under test
  - `StimulusConfig`, `CoverageSpec` and `ScoreboardConfig`: random stimulus, coverage and the comparison with a golden model

### chiplet

Lays a network out over several dies.

- **Source:** `src/sc_neurocore/chiplet/`
- **Tests:** `tests/test_chiplet/`
- **Start with:**
  - `ChipletTopology`: the dies and the links between them
  - `ChipletGenerator`: routing RTL for the topology
  - `PartitionAssignment` and `RoutingTable`: neurons on dies and routes between them
  - `DieThermal` and `PackageThermalReport`: steady and transient temperatures

### nir_bridge

Reads and writes networks in the Neuromorphic Intermediate Representation.

- **Source:** `src/sc_neurocore/nir_bridge/`
- **Tests:** `tests/test_nir_bridge/`
- **Start with:**
  - `NeuronGraph`: the hardware graph that the FPGA compiler takes
  - `NeuronSpec`, `ConnectionSpec` and `HierarchyInstanceSpec`: its neurons, connections and nested graphs

Nested graphs are flattened and keep their origin. Metadata that the hardware graph cannot hold is refused.

## Physical substrates

### spintronic

Maps bitstreams and weights to arrays of spintronic devices.

- **Source:** `src/sc_neurocore/spintronic/`
- **Tests:** `tests/test_spintronic/`
- **Start with:**
  - `SpintronicMapper` and `MappingResult`: the mapping to a crossbar
  - `SpintronicArray` and `SpintronicDeviceConfig`: the array and its devices
  - `MuMax3ScriptGenerator` and `MuMax3OutputParser`: scripts for the micromagnetic simulator MuMax3 and its results
  - `AgingModel` and `RadiationModel`: wear and radiation

### memristor

Maps weights to memristor crossbars.

- **Source:** `src/sc_neurocore/memristor/`
- **Tests:** `tests/test_memristor/`
- **Start with:**
  - `ConductanceModel`: variability of the conductance
  - `WriteVerifyProtocol`: programming a cell and checking it
  - `AgingSimulator`: drift over the lifetime
  - `CrossbarEstimator`: power, latency and area

### analog_bridge

Quantises weights and thresholds for analogue substrates.

- **Source:** `src/sc_neurocore/analog_bridge/`
- **Tests:** `tests/test_analog_bridge/`
- **Start with:**
  - `AnalogBridge` and `AnalogSubstrateProfile`: the quantisation and the chip's parameters
  - `EventDrivenInterface`: bitstreams to address events and back
  - `CalibrationRoutine`: adjustment to a measured chip

### optics

Simulates photonic parts and writes their netlists.

- **Source:** `src/sc_neurocore/optics/`
- **Tests:** `tests/test_optics/`
- **Start with:**
  - `PhotonicCompiler` and `CompilationResult`: from a bitstream to a mapping, a netlist and a simulation
  - `FDTDSolver` and `FDTD2DSolver`: field simulation in one and two dimensions
  - `MeepAdapter`: simulation with Meep, when it is installed
  - `CrosstalkModel` and `WaveguidePair` for [waveguide isolation](api/optics.md#66-crosstalkmodel-waveguidepair). A bank counts only neighbours present at each spacing. Its result identifies the backend that ran.

## Running and observing

### hypervisor

Shares one fabric between several networks.

- **Source:** `src/sc_neurocore/hypervisor/`
- **Tests:** `tests/test_hypervisor/`
- **Start with:**
  - `Hypervisor` and `Tenant`: the manager and one network on it
  - `Scheduler` and `SchedulingPolicy`: the division of the cycles
  - `PreemptionManager`: stopping a tenant with its state kept
  - `BitstreamFirewall`: address ranges of the tenants
  - `SLAMonitor` and `RegionHealth`: service limits and the health of a region

### digital_twin

Keeps a model in step with a device.

- **Source:** `src/sc_neurocore/digital_twin/`
- **Tests:** `tests/test_twinsync/`
- **Start with:**
  - `TwinSession`: the synchronisation of both sides
  - `TimeWarpEngine`: optimistic simulation with rollback
  - `DeltaCheckpoint` and `CheckpointAuditChain`: stored differences and their chain of hashes
  - `ReplayVerifier` and `DriftAutoCorrector`: replay and correction of drift
  - `FPGAMismatchModel`: weights with the imperfections of a device

## Learning and evolution

### evo_substrate

Evolves networks and their hardware layout.

- **Source:** `src/sc_neurocore/evo_substrate/` and `crates/evo_substrate_core/`
- **Tests:** `tests/test_evo_substrate/`
- **Start with:**
  - `Genome` with `TopologyGene`, `NeuronGene` and `PlasticityGene`: the genetic code
  - `MutationEngine` and `CrossoverEngine`: variation
  - `FitnessEvaluator` and `TournamentSelector`: selection
  - `ReplicationEngine`: the loop over the generations
  - `SafetyBounds` and `FormalSafetyGuard`: limits checked before a deployment
  - `OrganismEmitter`: NIR and Verilog of an organism

### meta_plasticity

Changes the parameters of learning rules while a network learns.

- **Source:** `src/sc_neurocore/meta_plasticity/`
- **Tests:** `tests/test_meta_plasticity/`
- **Start with:**
  - `MetaPlasticityEngine` and `EngineConfig`: the engine
  - `PlasticityRuleSet`: the parameters that it may change
  - `RuleEvolver`: evolutionary search for rule sets
  - `EWCProtection` and `SleepPhase`: protection and replay of what was learnt

### Online plasticity (`_native`)

Runs plasticity rules in Rust, on a GPU or in PyTorch.

- **Source:** `src/sc_neurocore/_native/`, `crates/autonomous_learning/` and
  `src/sc_neurocore/accel/go/autonomous_learning/`
- **Tests:** `tests/test_learning/`
- **Start with:**
  - `RustPlasticityRule` and `RustRuleLayer`: one rule and a layer of them in Rust
  - `RustWgpuRuleLayer`: the layer on a GPU

### federated

Trains one model on data that stays with its owners.

- **Source:** `src/sc_neurocore/federated/`
- **Tests:** `tests/test_federated/`
- **Start with:**
  - `FederatedRound`: one round from training to the aggregated gradient
  - `FederatedAggregator`: the majority of the bitstreams and the check of commitments
  - `DPMechanism` and `PrivacyAccountant`: bit flips and the privacy cost of all rounds
  - `SecretShare`: separate XOR sharing of a bitstream; no round uses it

## Biology

### bioware

Connects electrode recordings with a network and with optical stimulation.

- **Source:** `src/sc_neurocore/bioware/`
- **Tests:** `tests/test_bioware/`
- **Start with:**
  - `BioHybridSession`: one frame from the electrodes to the light
  - `SpikeDetector` and `SpikeSorter`: detection and sorting of spikes
  - `MEAToAERTranscoder` and `AERToSCConverter`: events and bitstreams
  - `SCToOptoEncoder`: optical power within a budget
  - `BiologicalSTDP`, `BCMPlasticity` and `HomeostaticPlasticity`: plasticity of the biological side

### bci_studio

Closes the loop between neural signals and a feedback command.

- **Source:** `src/sc_neurocore/bci_studio/`
- **Tests:** `tests/test_bci/`
- **Start with:**
  - `BCIStudio`: the whole loop
  - `BCIClosedLoopPrimitive`: one deterministic step with its trace
  - `SpikeCodec`: lossy compression of the signals
  - `LatencyProfiler`: percentiles of the latency

## Explanation and diagnosis

### explainability

Records why a spike fired.

- **Source:** `src/sc_neurocore/explainability/`
- **Tests:** `tests/test_explainability/`
- **Start with:**
  - `SpikeDecisionTree` and `ProvenanceTrace`: the decision and its way from the input
  - `SensitivityAnalyzer`: whether another threshold would change the decision
  - `CausalAttributor`: the share of each neuron before it
  - `VerifiabilityReport`: a report with hashes

### neuro_symbolic

Joins predictive coding with symbols stored as long binary vectors.

- **Source:** `src/sc_neurocore/neuro_symbolic/` and `crates/neuro_symbolic/`
- **Tests:** `tests/test_neuro_symbolic/`
- **Start with:**
  - `PredictiveCodingLayer`: a layer that passes prediction errors on
  - `Hypervector` and `SymbolEncoder`: binary vectors for symbols
  - `VerifiableInference` and `NeuroSymbolicSelfVerifier`: a prediction with its trace and the check of that trace

### stochastic_doctor

Finds correlation and drift in bitstreams.

- **Source:** `src/sc_neurocore/stochastic_doctor/` and `crates/stochastic_doctor_core/`
- **Tests:** `tests/test_stochastic_doctor/`
- **Start with:**
  - `StochasticDoctor`: the diagnosis of a layer
  - `BitstreamAuditReport` and `BitstreamAuditFinding`: its report
  - `DriftDetector`: a moving average that notices drift

### model_zoo

Holds neuron models as plug-ins and ready-made networks.

- **Source:** `src/sc_neurocore/model_zoo/`
- **Tests:** `tests/test_model_zoo/`
- **Start with:**
  - `PluginRegistry` and `NeuronPlugin`: the plug-ins and their base class
  - `LIFPlugin`, `IzhikevichPlugin`, `AdExPlugin` and `HodgkinHuxleyPlugin`: the models included
  - `VerilogGenerator` and `DocGenerator`: SystemVerilog and documentation of a plug-in

## Run the tests of a module

```bash
python -m pytest tests/test_hypervisor/ -q
```

## Rust crates

`engine/` is the only member of the workspace in `Cargo.toml`. It is built with maturin into the Python package
`sc_neurocore_engine`. The crates below are built on their own, so that the engine's wheel does not depend on them:

| Crate | Purpose |
| --- | --- |
| `crates/autonomous_learning/` | Online plasticity rules with a C interface |
| `crates/core_engine/` | Arithmetic of stochastic computing with a C interface |
| `crates/evo_substrate_core/` | Hot paths of `evo_substrate` |
| `crates/neuro_symbolic/` | Binary vectors for symbols and an associative memory |
| `crates/spike_stats_core/` | Distances and correlations of spike trains |
| `crates/stochastic_doctor_core/` | Correlation of bitstreams |
| `crates/tinysc_riscv/` | A runtime for RISC-V microcontrollers without an operating system |
