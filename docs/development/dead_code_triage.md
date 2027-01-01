<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2027 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2027 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Dead-code triage -->

# Dead-Code Triage

`tools/dead_code_report.py` lists every name of the package that no Python code in the repository uses. The
`dead-code-report` job of the Change Review workflow writes the list for each change and keeps it as an artefact for 30
days. This page records what the review of a list found.

The report is a reading list and decides nothing. The number of candidates never fails a job, no name is removed because
it stands in the list, and there is no list of accepted names. A name stays in the report until something uses it or a
reviewed change removes it.

## Write a report

```bash
python -m pip install --require-hashes -r requirements/vulture.txt
python tools/dead_code_report.py /tmp/dead-code
```

The scan takes up to two minutes. `findings.txt` holds the candidates, and `summary.md` holds their number by kind and
the ones Vulture is certain of.

## Review of 21 December 2026

The first list had 741 candidates. Vulture is certain of 42 of them. The review sorted all candidates by what the name
is, read every certain one, and searched the sources of all languages for the options that no Python code reads.

| Candidates | What they are | Result |
| ---: | --- | --- |
| 177 | Handlers of the Studio routes | Needed, FastAPI calls them |
| 144 | Configuration, fields and validators of the request models | Needed, Pydantic reads them |
| 35 | Methods, tasks and `__dir__` that a base class, PyTorch, the Studio's worker or the module system calls by name | Needed |
| 34 | Members of enumerations | Needed, a caller can choose them |
| 33 | Parameters of protocols and fields of typed dictionaries | Needed, they describe what other code provides |
| 201 | Fields of data classes | Most are results filled in for the caller; the others are inputs without an effect |
| 22 | Parameters | 21 are inputs without an effect; PyTorch's interface asks for one |
| 66 | Local values and attributes | Computed and not used |
| 16 | Constants | Unused names of formats and transports |
| 13 | Functions and classes | One is used by the package build, the others are listed below |

### Inputs without an effect

These are the findings that matter: a caller can set the value, and the result does not change. Each needs a decision,
which is to implement the input or to refuse it. None may be deleted silently, because callers may already pass it.

| Where | Input without an effect | State |
| --- | --- | --- |
| `security/zkp.py` | `ZKPVerifier.verify` accepted every opening | Repaired |
| `identity/substrate.py` | `IdentitySubstrate.step` computes the inhibitory and the memory feedback and never adds them to the cortical input | Repaired |
| `bridges/dna_simulation.py` | `NoiseModel(temperature_std_c)`; only the concentrations vary | Open |
| `compiler/intelligence/optical_encoding.py` | `encode_mzi_weights(mesh_type)` | Open |
| `compiler/intelligence/ucie_partitioning.py` | `advise_ucie_partition(connectivity, ucie_lane_gbps)` | Open |
| `hypervisor/hypervisor.py`, `hypervisor/tenant.py` | `admission_check(existing_tenants)`, `HypervisorConfig.migration_cooldown_ns` | Repaired |
| `debug/analyzer.py` | `causal_chain` listed every earlier spike, because the trace held no connectivity | Repaired |
| `layers/recurrent.py` | `SCRecurrentLayer(spectral_radius, feedback_strength)` had no effect on the weights | Repaired |
| `layers/recurrent.py` | `SCRecurrentLayer` builds state and input encoders and computes with floating-point rates, so `length` has no effect | Repaired: with `sampled=True` a step draws the bitstreams |
| `neurons/models/brunel_wang.py` | `tau_nmda_rise`, `tau_nmda_decay` | Open |
| `neurons/models/direction_selective_rgc.py` | `direction_pref` | Open |
| `quantum/noise_models.py` | `HeronR2NoiseParams.t2_us`, `gate_time_1q_ns`, `gate_time_2q_ns` | Repaired |
| `uvm_gen/_config.py` | `StimulusConfig.lfsr_seed_range`, `max_consecutive_ones`, `max_consecutive_zeros`; `CoverageSpec.formal_property_map`; `ScoreboardConfig.tolerance_bits`, `check_probability`, `golden_model_type` | Repaired 2027-01-01: the first three limit what the bench sends, the tolerance and the probability act in the scoreboard; a property map and another kind of reference are refused |
| `asic_flow/design.py`, `asic_flow/signoff.py` | `DesignParams.reset_active_low`, `aspect_ratio`, `io_margin_um`; `OCVConfig.clock_cell_early`, `clock_cell_late` | Repaired: the factors of the clock cells 2026-12-25, the others 2027-01-01. The level of the reset selects the edge that its window times; ratio and margin are demands on the floor plan |
| `hardware/device.py` | `DeviceSpec.axons_per_core` | Repaired 2027-01-01: a mapping that needs more axons on a core does not fit |
| `chiplet/hierarchical_boundary.py` | `BoundarySyncConfig.decorrelation_buffer_bits`, `sync_interval_timesteps` | Repaired 2027-01-01: `BoundarySyncProtocol.exchange` uses both |
| `energy_accounting/` | `HardwareCostModel.memory_write_pj` | Repaired |
| `energy_accounting/` | `DutyCycleConfig.bitstream_length_scale`, `pruning_fraction` | Repaired |
| `debug/sc_scope.py` | `TransportConfig.baud_rate`, `dma_base_addr`, `dma_length`, `timeout_ms`; the triggers for correlation and error budget | Repaired: a hardware source does not connect without the class of a deployment, for which the fields are; both triggers fire |
| `control/` | `AdaptiveLoopConfig.enable_logging`; `RuntimeConfig.ecc_overhead_bits` | Repaired |
| `analog_bridge/` | `AnalogSubstrateProfile.tau_mem_range`, `tau_syn_range`, `max_fanin` | Repaired: a neuron that asks for more is refused |
| `spintronic/` | `SpintronicDeviceConfig.retention_years`; `SkyrmionHallCorrector.dmi_strength`; the weights of the generated circuit | Repaired: they set `retention_failure`, the size of the skyrmion and the sums of the rows |
| `optics/photonic_layer.py` | `PhotonicBitstreamLayer.laser_power` | Repaired: it sets the intensity |
| `evo_substrate/` | `SafetyBounds.max_replications_per_gen`; `Organism.lifespan_steps`; `ResourceBudget.max_power_mw`; `FitnessEvaluator(fitness_type)` | Repaired |
| `continual/` | `PlasticityConfig.homeostatic_target` | Stays: a start value that the learner hands to the caller, like the other fields of the class |
| `distillation/` | `SelfDistiller.T_student` | Repaired |
| `audio/ssgf_engine.py` | `SSGFConfig.K_base`, `K_alpha` | Repaired |
| `network/sc_compte_wm.py` | `SCCompteProtocolSpec.cue_duration_ms`, `delay_duration_ms`, `response_duration_ms`, `response_current_pa`, `distractor_delay_ms`; the runs take these times from `SCCompteWMBehaviorProtocol` or from the epochs of the caller | Open |
| `spike_codec/` | `NativeWaveformOptions.denoise_background` | No finding: the Rust engine reads it |
| `adapters/holonomic/` | `encode(domain_state)` in all sixteen adapters, `keystone_frequency` in the resonance kernel, and eleven parameters such as `sec_lambda`, `hrv_resonance` and `zeta_source` | Open |

### Functions nothing calls

`_sexp` and `_scosh` in `neurons/models/butera_respiratory.py` are private and unused. `_fast_sigmoid_proxy` in
`accel/jax_backend.py` was so too and is gone since 2026-12-27. `BindOp`, `execute_posner_circuit`, `get_chunks`,
`jit_vec_mac`, `sc_inclusive_compatibility` and `sc_symmetric_compatibility` are public, and no test calls them. They
need a test or a deprecation.
Since 2026-12-26 tests run `execute_posner_circuit` on the Aer simulator.
