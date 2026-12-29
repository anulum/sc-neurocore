<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SC-NeuroCore — Compiler surface policy -->

# Compiler Surface Policy

This page defines the root-level `sc_neurocore.compiler` API boundary. The
package facade exports the stable symbols used by ordinary compiler clients.
Some modules remain direct public modules because existing workflows import
them by module path. The remaining modules are internal build tools used by the
compiler facade, deployment facade, or hardware evidence pipeline.

Use `from sc_neurocore.compiler import ...` for facade symbols. Import direct
public modules only when their module path is shown below. Internal build tools
can change without a deprecation window.

## Root Module Decisions

| Module | Status | Decision |
| --- | --- | --- |
| `_cordic_pair_stages` | internal build tool | Emits phase decoding, split addition and final rounding for the paired Q8.8 rotations in `cordic_pair`. |
| `_driver_words` | internal build tool | Checks the format of the generated drivers and writes the C functions that encode their words. |
| `_fixed_divisor` | internal build tool | Evaluates constant denominators with the arithmetic of the generated targets, for the lowering and for the numeric contract. |
| `_ir_equivalence_models` | internal build tool | Symbolic references for the bit-exact LFSR encoder, signed fixed-point LIF and Q8.8 DCLS transitions, plus the Q8.16 references for graph aggregation, Kuramoto phase updates and softmax attention with constant operands, and references for packed, temporal and arithmetic operations. |
| `_ir_equivalence_reference` | internal build tool | Builds the independent reference of a verified canonical IR graph and its declared ports for the bounded IR equivalence proof. |
| `_sby_runner` | internal build tool | Shared SymbiYosys task runner behind the equivalence and property proof runners. |
| `_verilog_folded_datapath` | internal build tool | Combinational processing-element emitter reached through the stable Verilog compiler facade. |
| `_verilog_integrators` | internal build tool | Fixed-point lowering for Euler, Gauss-Seidel, RK4, exponential-Euler, and map recurrences. |
| `_verilog_neuron_core` | internal build tool | Shared next-state, event, stochastic-threshold, and reset fragment builder for both RTL forms. |
| `_verilog_registered_module` | internal build tool | Clocked state-owning module emitter reached through the stable Verilog compiler facade. |
| `_word_equivalence` | internal build tool | Evaluates typed words for co-simulation and emits symbolic word and register reference relationships. |
| `adaptive_precision` | public facade | Package-level exports provide the adaptive precision planning API. |
| `auto_tune` | internal build tool | Internal heuristic helper used by precision planning workflows. |
| `block_floating` | direct public module | Shared-exponent format types are imported directly by quantization workflows. |
| `block_floating_quantization` | direct public module | Block-floating dense compilation helpers are direct quantization surfaces. |
| `c_expr_emitter` | internal build tool | C/C++ (`ap_fixed`) expression emitter behind the HLS exporter. |
| `c_fixed_emitter` | internal build tool | Bit-exact integer C/Rust expression emitter behind the bit-true kernel. |
| `certification_gen` | internal build tool | Deployment evidence generator reached through `deployment`. |
| `cocotb_gen` | internal build tool | Testbench generator reached through `deployment`. |
| `compiler_impl` | internal build tool | Legacy implementation module behind documented compiler entry points. |
| `constraint_gen` | direct public module | Timing constraint generator has direct tests and documentation. |
| `cordic` | public facade | Package-level exports evaluate signed circular CORDIC and report the clocked unit's fixed latency. |
| `cordic_native` | public facade | Package-level exports generate portable C11 and Rust evaluators for the same integer recurrence. |
| `cordic_pair` | direct public module | Generates a stallable sine and cosine pipeline for signed Q8.8 radians, with its transfer timing and route selection. |
| `cordic_pipeline` | internal build tool | Generates the two independent Q8.8 rotation controllers used by `cordic_verilog`. |
| `cordic_rotation` | internal build tool | Builds the rotation datapath used by the clocked sine and cosine generators in `cordic_verilog`. |
| `cordic_verilog` | public facade | Package-level export generates clocked circular function units with ready/valid flow control. |
| `deployment` | direct public module | Deployment facade aggregates constraints, drivers, evidence, and multi-target helpers. |
| `discrete_function_programs` | internal build tool | Builds the exact `round()` (ties to even) and `heaviside()` integer programs that the function-unit programs emit. |
| `discrete_function_units` | internal build tool | Integer reference of `round()` and `heaviside()` on signed fixed-point words, mirrored by the programs and the RTL. |
| `equation_lowering` | internal build tool | Validates authored callable bindings and prepares held state, diffusion and threshold intrinsics for every neuron compiler entry point. |
| `equation_state` | internal build tool | Represents authored held-state words as identity maps or zero derivatives without mutating the caller's runtime model. |
| `equation_compiler` | public facade | Package-level exports provide equation-to-FPGA helpers. |
| `equation_ir_compiler` | internal build tool | Compiles maintained equation models into verified native scalar and state graphs; `EquationIR`, `compile_to_ir` and `recompile_ir` are exported through the `equation_compiler` facade. |
| `equivalence_check` | internal build tool | SymbiYosys equivalence runner behind the hardware evidence pipeline. |
| `equivalence_miter` | internal build tool | Sequential-equivalence miter builder feeding the equivalence runner. |
| `diffusion_noise` | internal build tool | Lowers the diffusion-noise symbol `xi` to `randn(XI_SITE) * (1/sqrt(dt))` before RTL and kernel emission; refuses `noise_rng` and sub-stepped `xi`. |
| `philox_threshold` | internal build tool | Lowers a `threshold_rng="philox"` stochastic threshold to the level threshold `rand(STOCHASTIC_SITE) < p` before RTL and kernel emission. |
| `exact_normal` | internal build tool | Integer reference of the 60-bit `randn()` lowering (`random_precision="exact"`) the random-unit programs mirror. |
| `expr_lut_tables` | internal build tool | Shared transcendental look-up tables for the expression emitters. |
| `fixed_expression_ranges` | direct public module | Conservative encoded argument intervals with the expression datapath's rounding and signed narrowing. |
| `fixed_point_quantization` | direct public module | Fixed-point quantization primitives back direct quantization workflows. |
| `formal_evidence` | internal build tool | Evidence writer used by hardware audit pipelines. |
| `formal_property_check` | internal build tool | SymbiYosys RTL-property runner behind the hardware evidence pipeline. |
| `fpga_wrapper` | internal build tool | Wrapper generator behind compiler and deployment paths. |
| `function_call_accuracy` | direct public module | Measures individual call-domain interval hulls with explicit mathematical-domain exclusions and sampled or exhaustive scope. |
| `function_call_domains` | direct public module | Source-located per-call domains and accuracy records for authored equations, events and implicit integration calls. |
| `function_unit_hardware` | public facade | Package-level exports list standalone functions and emit isolated combinational RTL using the existing arithmetic. |
| `function_unit_ir` | internal build tool | Straight-line 64-bit integer program behind the `v2` function units and the random draws, emitted to Verilog, C and Rust. |
| `function_unit_programs` | internal build tool | Builds each `v2` function unit as an integer program for the expression emitters. |
| `function_units` | internal build tool | Integer reference of the `v2` function units that the RTL and the bit-true kernel mirror. |
| `guarantee_summary` | direct public module | Writes, beside an emitted IR top level, which library module, formal job, co-simulation or stochastic estimate each operation rests on (`compile-ir`). |
| `guard_bits` | internal build tool | Static-analysis primitive reached through `static_analysis`. |
| `hardware_numeric_contract` | direct public module | Reports the RTL encoding of a neuron at a chosen fixed-point format for Studio and compiler consumers. |
| `host_driver_gen` | internal build tool | Host driver generator reached through `deployment`. |
| `ir_equivalence` | internal build tool | Bounded equivalence proof of an emitted IR top level against its independent reference, behind `compile-ir --equivalence-depth`. |
| `ir_type_checker` | public facade | Package-level exports provide stochastic IR validation helpers. |
| `layer_precision` | internal build tool | Validated row model behind adaptive precision layer manifests. |
| `length_planner` | internal build tool | Validated layer-length planner behind adaptive precision manifests. |
| `live_control` | public facade | Package-level exports provide live MMIO control specs. |
| `live_control_ops` | internal build tool | Implementation module for live-control operations. |
| `live_control_specs` | internal build tool | Implementation module for live-control spec records. |
| `live_control_types` | internal build tool | Implementation module for live-control type aliases. |
| `lut_accuracy` | internal build tool | Measures the transcendental tables against the Python model for the validation report. |
| `magnitude_function_programs` | internal build tool | Builds the exactly rounded `hypot()` integer program emitted by the `v2` function units to Verilog, C and Rust. |
| `magnitude_function_units` | internal build tool | Integer reference of the saturated, nearest-code `hypot()` result mirrored by the `v2` function-unit programs. |
| `manifest_gen` | internal build tool | Manifest helper used by validation and compiler evidence paths. |
| `mixed_dense_kernel` | internal build tool | Numeric kernel behind mixed dense compilation. |
| `mixed_dense_quantization` | direct public module | Mixed dense compiler helpers are direct quantization surfaces. |
| `mixed_precision` | compatibility facade | Backward-compatible facade for mixed-precision solver imports. |
| `mixed_precision_spec` | internal build tool | Data model behind the mixed-precision facade. |
| `mlir_emitter` | public facade | Package-level exports provide MLIR bundle emission. |
| `multi_target` | internal build tool | Multi-target comparison helper reached through `deployment`. |
| `narrow_exponential_ranges` | internal build tool | Bounds the output codes of the Q8.8 and Q16.16 integer exponential programs; range proofs reach it through `fixed_expression_ranges`. |
| `native_program` | internal build tool | Lowers function-unit and random-unit integer programs into native graph instructions for the equation IR compiler; defines the `NativeWordBuilder` protocol it lowers into. |
| `neuron_ports` | direct public module | Lists the states and parameter inputs of a module compiled with `control_ports=True`, with the words that encode the model's values. |
| `operator_abstraction` | internal build tool | Lifts an internal result to a free input to abstract a multiplier for tractable unbounded proofs. |
| `overflow_proof` | internal build tool | Static-analysis proof primitive reached through `static_analysis`. |
| `pipeline` | public facade | Package-level exports provide the compiler pipeline. |
| `pipeline_analysis` | internal build tool | Static-analysis primitive reached through `static_analysis`. |
| `power_accuracy` | direct public module | Measures literal or dynamic powers against independent Decimal values, recording the exact domain, sampling and a separate global arithmetic bound. |
| `power_unit_programs` | internal build tool | Builds bounded Q56 logarithm/exponential power programs for Verilog, C, Rust and native IR. |
| `power_units` | direct public module | Independent arbitrary-precision power reference and literal-exponent format with original sign and parity. |
| `power_estimator` | direct public module | Power estimator has direct tests and documentation. |
| `precision_config` | direct public module | Precision configuration types are direct mixed-precision surfaces. |
| `precision_pairs` | internal build tool | Preset/configuration helper behind precision planning. |
| `precision_presets` | internal build tool | Preset registry behind mixed-precision facade. |
| `precision_search` | internal build tool | Feasible width and stream-length candidates and error bounds for the synapse planner. |
| `precision_solver` | direct public module | Constraint solver has direct tests and documented usage. |
| `proof_transforms` | public facade | Package-level exports provide the opt-in formal-proof transform registry. |
| `q_format` | direct public module | Q-format types are direct quantization surfaces. |
| `quantization_reports` | internal build tool | Report records are re-exported through quantization surfaces. |
| `quantize_core` | compatibility facade | Backward-compatible import surface for `quantizer`. |
| `quantizer` | public facade | Package-level exports provide canonical quantization helpers. |
| `random_unit_programs` | internal build tool | Builds the `rand()`, `randn()` and `poisson()` units as integer programs for the expression emitters. |
| `random_units` | internal build tool | Philox4x32-10 reference and the draw conversions shared by the equation neuron and the compiler. |
| `reciprocal_root_programs` | internal build tool | Builds the saturated, nearest-code `rsqrt()` program with bounded two-limb product comparisons for Verilog, C, Rust and native IR. |
| `reciprocal_root_units` | internal build tool | Independent integer reciprocal-root reference with explicit positive domain, half-up rounding and saturation. |
| `resource_estimator` | internal build tool | Deployment estimator reached through `deployment`. |
| `riscv_driver` | direct public module | RISC-V driver generator has direct tests and documentation. |
| `rtl_refusals` | direct public module | `RtlCompileRefusal`, the authored refusal of an equation the RTL cannot bind (a name with no signal, an unknown function, a reset of a name that is not a state); a `ValueError`. |
| `sby_formal` | internal build tool | SymbiYosys script generator reached through `deployment`. |
| `sensitivity_analysis` | direct public module | Sensitivity analysis has direct tests and adaptive-precision usage. |
| `signed_literals` | internal build tool | Resolves signed numeric literals before fixed-point encoding. |
| `slr_placement` | internal build tool | Placement helper reached through `deployment`. |
| `static_analysis` | direct public module | Static-analysis facade aggregates guard, proof, pipeline, power, and SVA helpers. |
| `sva_gen` | direct public module | SVA generator has direct tests and documentation. |
| `synapse_planner` | internal build tool | Validated synapse planner behind adaptive precision manifests and Studio auto-tuning. |
| `synapse_precision` | internal build tool | Validated row model behind adaptive precision synapse manifests. |
| `testbench_gen` | direct public module | Verilog testbench generator has direct tests and documentation. |
| `validation` | direct public module | Adaptive-runtime validation is re-exported by a compatibility facade. |
| `verilog_compiler` | compatibility facade | Historical two-function import surface delegating to the registered and folded emitters. |
| `verilog_compiler_config` | internal build tool | Fixed-point geometry, range diagnostics, and backend policy record for Verilog emission. |
| `verilog_expr_emitter` | internal build tool | Fixed-point AST lowerer with deterministic product rounding, shared LUT geometry, and fail-closed stochastic rounding. |
| `whitebox_taps` | internal build tool | Instruments a module to expose internal state as taps for unbounded equivalence proofs. |
| `wide_exponential_ranges` | internal build tool | Bounds the output codes of the wide exponential programs with rational envelopes; range proofs reach it through `fixed_expression_ranges`. |
| `wide_function_accuracy` | internal build tool | Checks wide arithmetic against an independent high-precision reference. |
| `wide_function_units` | internal build tool | Builds the checked 128-bit function programs shared by the native and direct compilers. |

## Enforcement

`tests/test_compiler_surface_policy.py` reads this table and the filesystem on
each run. A new root compiler module must either join the package facade, become
a direct public or compatibility module, or appear here as an internal build
tool with a clear reason.

`operator_abstraction` and `whitebox_taps` are intentionally proof-only build
tools, not production compiler flags. Proof pipelines select them through
`sc_neurocore.compiler.proof_transforms` or the package-level
`apply_proof_transform` / `list_proof_transforms` facade. `quantize_core` remains
a compatibility facade for legacy quantizer imports and is pinned by
`tests/test_compiler_compat_facades.py`.
