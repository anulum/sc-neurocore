<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore -->

# Adaptive Reliability API Reference

This document provides the complete API reference for adaptive reliability
compiler intelligence features and research platform classes.

## Compiler Intelligence Features (§68–§76)

### §68. Approximate Computing Configurator

**`configure_approximation(equations, *, target_savings_pct=30.0, max_error_pct=5.0)`**
Trades precision for energy by identifying variables that can tolerate reduced bit-widths or aggressive truncation.

### §69. Energy Harvesting Modeler

**`model_energy_harvest(design_power_uw, *, harvester_type="solar", harvester_area_cm2=1.0, environment="indoor")`**
Analyses the feasibility of running the compiled design on batteryless edge devices using ambient energy.

### §70. Aging-Aware Timing Predictor

**`predict_aging(initial_fmax_mhz, *, voltage_v=0.9, temperature_c=85.0, years=10.0)`**
Predicts circuit degradation over time due to NBTI and HCI, generating derated timing bounds.

### §71. DVFS Controller Generator

**`generate_dvfs_controller(module_name, *, operating_points=None, spike_rate_thresholds=None)`**
Generates a dynamic voltage and frequency scaling (DVFS) state machine that scales performance based on network spike rate.

### §72. Pareto Frontier Explorer

**`explore_pareto(equations, *, widths=None, pipeline_depths=None)`**
Sweeps compilation parameters to find the non-dominated set of configurations balancing power, area, and latency.

### §73. Post-Quantum IP Content-Digest Boundary

**`protect_ip_pqc(module_name, equations, *, algorithm="CRYSTALS-Dilithium", security_level=3, require_pqc=False)`**
Computes a canonical SHA3-256 content digest over the module name and all equation keys and expressions, returning `quantum_safe=False`, `cryptographic_signature=False`, `signature_hex=""`, and `key_size_bits=0`. Cryptographic FIPS 204 (ML-DSA / CRYSTALS-Dilithium) signing is not implemented in `sc-neurocore`; pass `require_pqc=True` to fail closed with `NotImplementedError`.

### §74. Statistical Fault Injector

**`run_fault_campaign(equations, data_width=16, *, num_injections=1000, seed=42)`**
Runs a statistical fault injection campaign to measure the Soft Error Rate (SER) and Silent Data Corruption (SDC) rate.

### §75. Static Timing Closer

**`verify_timing_closure(equations, *, target_freq_mhz=250.0, data_width=16)`**
Performs formal static timing analysis (STA) on the generated RTL to verify critical path delays.

### §76. Telemetry Ingestor

**`ingest_telemetry(telemetry_data, twin_states, *, drift_threshold=0.1)`**
Closes the loop between physical hardware and the compiler's digital twin by ingesting physical telemetry.

## Frontier Hardware Platforms

The platform registry includes 4 speculative compute paradigms (8 profiles):

1. **Thermodynamic (`thermodynamic`)**: Harnesses ambient thermal noise (kBT) for computing via thermal equilibration (`extropic_epu`, `normal_cn101`).
2. **Probabilistic (`probabilistic`)**: Uses unstable nanomagnets (stochastic MTJ) to create fluctuating p-bits (`purdue_pbit`, `tohoku_sot_pbit`).
3. **Polariton (`polariton`)**: Uses exciton-polariton Bose-Einstein condensates for ultrafast computation (`marvell_polariton`, `stanford_polariton`).
4. **Metamaterial (`metamaterial`)**: Uses acoustic or optical metamaterials for passive spatial computing (`mit_metamaterial`, `penn_acoustic_meta`).

See the [Compiler Intelligence Guide](compiler_intelligence.md) and [Research Platforms Guide](research_platforms.md) for detailed usage examples and physics properties.
