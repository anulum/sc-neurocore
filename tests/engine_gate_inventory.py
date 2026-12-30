# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Engine requirements of the binding tests

"""Check the reviewed binding tests against the Python modules in the Git index."""

from __future__ import annotations

import ast
from pathlib import Path
import sys
import unicodedata

from tests.engine_gate_provenance import module_gate
from tools.docstring_policy_git import git_bytes
from tools.docstring_policy_scope import PolicyError

EXPECTED_BINDINGS = 257
# Pinned inventory of binding-test modules gated by require_engine().
# A file may leave this tuple only by deliberately changing its guard
# (for example to pytest.importorskip) — never by silently dropping it.
GUARDED_BINDING_FILES = (
    "tests/equivalence/test_attention_equiv.py",
    "tests/equivalence/test_bitstream_equiv.py",
    "tests/equivalence/test_encoder_equiv_encoder_blueprint_semantics.py",
    "tests/equivalence/test_encoder_equiv_lfsr_blueprint_semantics.py",
    "tests/equivalence/test_gnn_equiv.py",
    "tests/equivalence/test_layer_equiv.py",
    "tests/equivalence/test_neuron_equiv.py",
    "tests/test_adaptive_threshold_if_engine_binding.py",
    "tests/test_adaptive_threshold_if_parity.py",
    "tests/test_adc_to_spike_engine_binding.py",
    "tests/test_adex_engine_binding.py",
    "tests/test_alpha_parity.py",
    "tests/test_arcane_neuron_rust_python_parity.py",
    "tests/test_basic_engine_binding.py",
    "tests/test_bit_true_threshold.py",
    "tests/test_bitstream_averager.py",
    "tests/test_bitstream_batch_encode.py",
    "tests/test_bitstream_engine_binding.py",
    "tests/test_bitstream_pack.py",
    "tests/test_bitstream_unpack.py",
    "tests/test_brunel_fixed_point_engine_binding.py",
    "tests/test_brunel_fixed_point_engine_binding_allocation.py",
    "tests/test_brunel_fixed_point_engine_binding_inputs.py",
    "tests/test_brunel_wang_engine_binding.py",
    "tests/test_catalogue_kernel_replay.py",
    "tests/test_causality_engine_binding_runtime.py",
    "tests/test_causality_engine_python_agreement.py",
    "tests/test_cazelles_map_engine_binding.py",
    "tests/test_chialvo_map_engine_binding.py",
    "tests/test_cli_resource_check.py",
    "tests/test_coba_lif_engine_binding.py",
    "tests/test_compiler_proof_transforms.py",
    "tests/test_compte_wm_engine_binding.py",
    "tests/test_cordiv_engine_bindings.py",
    "tests/test_correlation_engine_binding.py",
    "tests/test_cortical_inject_engine_binding.py",
    "tests/test_cortical_injection_engine_binding_runtime.py",
    "tests/test_courage_nekorkin_map_engine_binding.py",
    "tests/test_covariance_engine_binding_runtime.py",
    "tests/test_dcls_engine_binding.py",
    "tests/test_decoding_engine_binding.py",
    "tests/test_decoding_engine_binding_runtime.py",
    "tests/test_default_neuron_engine_binding.py",
    "tests/test_dense_cosim.py",
    "tests/test_dense_layer_engine_binding_allocation.py",
    "tests/test_dense_layer_engine_binding_copy.py",
    "tests/test_dense_layer_engine_binding_goldens.py",
    "tests/test_dense_layer_engine_binding_protocol.py",
    "tests/test_dense_layer_engine_binding_runtime.py",
    "tests/test_dense_layer_engine_binding_serialization.py",
    "tests/test_differentiable_dense_engine_binding_runtime.py",
    "tests/test_dimensionality_engine_binding.py",
    "tests/test_distance_engine_binding.py",
    "tests/test_dna_hybridization_engine_binding_runtime.py",
    "tests/test_dna_kinetics_engine_refusals.py",
    "tests/test_ei_network_engine_binding.py",
    "tests/test_energy_lif_engine_binding.py",
    "tests/test_energy_lif_engine_binding_allocation.py",
    "tests/test_energy_lif_engine_binding_inputs.py",
    "tests/test_engine_global_pickle.py",
    "tests/test_engine_lif_vector_run.py",
    "tests/test_engine_probability_array_encoding.py",
    "tests/test_engine_v3_bitstream_kernels_fast_bernoulli.py",
    "tests/test_engine_v3_bitstream_kernels_fast_prng.py",
    "tests/test_engine_v3_bitstream_kernels_parallel_batch_encode_numpy.py",
    "tests/test_engine_v3_bitstream_kernels_simd_bernoulli_encode.py",
    "tests/test_engine_v3_bitstream_kernels_simd_pack.py",
    "tests/test_engine_v3_dense_kernels_batch_forward.py",
    "tests/test_engine_v3_dense_kernels_flat_weight_storage.py",
    "tests/test_engine_v3_dense_kernels_forward_numpy.py",
    "tests/test_engine_v3_dense_kernels_fused_and_popcount.py",
    "tests/test_engine_v3_dense_kernels_fused_kernel.py",
    "tests/test_engine_v3_dense_kernels_rayon_threshold.py",
    "tests/test_engine_v3_dense_kernels_simd_fused_and_popcount.py",
    "tests/test_engine_v3_dense_kernels_zero_copy_prepacked_numpy.py",
    "tests/test_engine_v3_lif_kernels_branchless_lif.py",
    "tests/test_engine_v3_lif_kernels_multi_neuron_batch.py",
    "tests/test_engine_v3_lif_kernels_zero_alloc_lif.py",
    "tests/test_engine_v3_thread_pool_configuration.py",
    "tests/test_equation_ir_compiler.py",
    "tests/test_equation_map_time_step.py",
    "tests/test_equation_state.py",
    "tests/test_ermentrout_kopell_map_engine_binding.py",
    "tests/test_ermentrout_kopell_pop_parity.py",
    "tests/test_escape_rate_engine_binding.py",
    "tests/test_evidence_packet.py",
    "tests/test_evo_substrate/test_engine_bindings.py",
    "tests/test_evolution_engine_binding_runtime.py",
    "tests/test_expif_engine_binding.py",
    "tests/test_fault_engine_bindings.py",
    "tests/test_fitzhugh_nagumo_engine_binding.py",
    "tests/test_fitzhugh_rinzel_engine_binding.py",
    "tests/test_fixed_point_lif_engine_binding.py",
    "tests/test_fixed_point_lif_engine_binding_allocation.py",
    "tests/test_fixed_point_lif_engine_binding_inputs.py",
    "tests/test_fixed_point_lif_engine_binding_wide_difference.py",
    "tests/test_glif_engine_binding.py",
    "tests/test_gnn_sc_mode.py",
    "tests/test_gpfa_engine_binding.py",
    "tests/test_graph_forward_rtl_cosim.py",
    "tests/test_hdc_python_bit_stream_tensor_inputs.py",
    "tests/test_hdl_binding.py",
    "tests/test_hindmarsh_rose_engine_binding.py",
    "tests/test_huber_braun_rust_python_parity.py",
    "tests/test_ibarz_tanaka_map_engine_binding.py",
    "tests/test_information_engine_binding.py",
    "tests/test_iqif_engine_binding.py",
    "tests/test_ir_constants_rtl.py",
    "tests/test_ir_dense_rtl.py",
    "tests/test_ir_equivalence.py",
    "tests/test_ir_identifiers.py",
    "tests/test_ir_neuron_text.py",
    "tests/test_ir_python.py",
    "tests/test_ir_runtime_check.py",
    "tests/test_ir_scalar_runtime.py",
    "tests/test_ir_source.py",
    "tests/test_ir_state_runtime.py",
    "tests/test_ir_streaming_runtime.py",
    "tests/test_ir_sv_target_report.py",
    "tests/test_ir_word_delay.py",
    "tests/test_izhikevich2007_engine_binding.py",
    "tests/test_izhikevich_engine_binding.py",
    "tests/test_jansen_rit_parity.py",
    "tests/test_kuramoto_engine_binding_runtime.py",
    "tests/test_kuramoto_python.py",
    "tests/test_kuramoto_ssgf_python.py",
    "tests/test_kuramoto_step_rtl_cosim.py",
    "tests/test_lapicque_engine_binding.py",
    "tests/test_lfp_engine_binding.py",
    "tests/test_lgssm_engine_binding.py",
    "tests/test_mat_engine_binding.py",
    "tests/test_mat_engine_binding_allocation.py",
    "tests/test_mat_engine_binding_configuration.py",
    "tests/test_mat_engine_binding_inputs.py",
    "tests/test_mckean_engine_binding.py",
    "tests/test_mckean_source_engine_binding.py",
    "tests/test_medvedev_map_engine_binding.py",
    "tests/test_mihalas_niebur_engine_binding.py",
    "tests/test_mixed_dense_engine_binding.py",
    "tests/test_multihead_attention.py",
    "tests/test_native/test_gil_batch_concurrency.py",
    "tests/test_native/test_gil_batch_parity.py",
    "tests/test_native_equation.py",
    "tests/test_native_equation_arithmetic.py",
    "tests/test_native_equation_clock.py",
    "tests/test_native_equation_commits.py",
    "tests/test_native_equation_discrete_functions.py",
    "tests/test_native_equation_division.py",
    "tests/test_native_equation_events.py",
    "tests/test_network_engine_binding.py",
    "tests/test_numeric_predicate_codegen.py",
    "tests/test_native_equation_expressions.py",
    "tests/test_native_equation_functions.py",
    "tests/test_native_equation_hypot.py",
    "tests/test_native_equation_integrators.py",
    "tests/test_native_equation_powers.py",
    "tests/test_native_equation_rsqrt.py",
    "tests/test_native_equation_scheduling.py",
    "tests/test_native_equation_source.py",
    "tests/test_native_program.py",
    "tests/test_network_runner_engine_binding.py",
    "tests/test_network_runner_engine_binding_runtime.py",
    "tests/test_neural_decoders_engine_binding_runtime.py",
    "tests/test_nmda_neuron_backends.py",
    "tests/test_non_resetting_lif_engine_binding.py",
    "tests/test_non_resetting_lif_engine_binding_allocation.py",
    "tests/test_non_resetting_lif_engine_binding_configuration.py",
    "tests/test_non_resetting_lif_engine_binding_inputs.py",
    "tests/test_non_resetting_lif_engine_binding_serialization.py",
    "tests/test_nonlinear_lif_rust_python_parity.py",
    "tests/test_ollivier_ricci_engine_binding.py",
    "tests/test_optimizer/test_engine_bindings.py",
    "tests/test_optimizer_resource_compiled_fit.py",
    "tests/test_parametric_lif_rust_python_parity.py",
    "tests/test_pareto_engine_binding_runtime.py",
    "tests/test_partition_engine_binding.py",
    "tests/test_patterns_engine_binding.py",
    "tests/test_patterns_engine_binding_runtime.py",
    "tests/test_pernarowski_engine_binding.py",
    "tests/test_petri_net.py",
    "tests/test_phi_engine_bindings.py",
    "tests/test_photonic_engine_binding_runtime.py",
    "tests/test_ping_engine_binding.py",
    "tests/test_point_process_engine_binding.py",
    "tests/test_poisson_engine_binding.py",
    "tests/test_predictive_coding_engine_bindings.py",
    "tests/test_quantum_annealing_engine_binding_runtime.py",
    "tests/test_rate_engine_binding.py",
    "tests/test_resonate_and_fire_parity.py",
    "tests/test_rk4_hodgkin_huxley_substep_parity.py",
    "tests/test_row_order_engine_binding.py",
    "tests/test_rulkov_map_engine_binding.py",
    "tests/test_runtime_check_evidence_packet.py",
    "tests/test_rust_attention_softmax.py",
    "tests/test_rust_graph_sparse.py",
    "tests/test_rust_rk4_neuron_parity.py",
    "tests/test_sc_clipped_logistic_bursting_map_engine_binding.py",
    "tests/test_sc_clipped_rational_recovery_map_engine_binding.py",
    "tests/test_sc_four_state_glif_engine_binding.py",
    "tests/test_sc_inference_engine_binding.py",
    "tests/test_sc_network_benchmark.py",
    "tests/test_sc_non_resetting_adaptive_lif_engine_binding_allocation.py",
    "tests/test_sc_non_resetting_adaptive_lif_engine_binding_configuration.py",
    "tests/test_sc_non_resetting_adaptive_lif_engine_binding_inputs.py",
    "tests/test_sc_non_resetting_adaptive_lif_engine_binding_serialization.py",
    "tests/test_sc_normalized_energy_lif_engine_binding_allocation.py",
    "tests/test_sc_normalized_energy_lif_engine_binding_configuration.py",
    "tests/test_sc_normalized_energy_lif_engine_binding_inputs.py",
    "tests/test_sc_normalized_energy_lif_engine_binding_serialization.py",
    "tests/test_sc_resetting_mat_engine_binding_allocation.py",
    "tests/test_sc_resetting_mat_engine_binding_configuration.py",
    "tests/test_sc_resetting_mat_engine_binding_inputs.py",
    "tests/test_sc_resetting_wilson_hr_engine_binding.py",
    "tests/test_sc_scaled_reset_adaptive_if_engine_binding.py",
    "tests/test_sc_sigma_delta_accumulator_engine_binding_allocation.py",
    "tests/test_sc_sigma_delta_accumulator_engine_binding_configuration.py",
    "tests/test_sc_sigma_delta_accumulator_engine_binding_inputs.py",
    "tests/test_sc_sigma_delta_accumulator_engine_binding_serialization.py",
    "tests/test_sc_three_state_phantom_rust_python_parity.py",
    "tests/test_sc_upward_crossing_rulkov_map_engine_binding.py",
    "tests/test_scaling_benchmark_rust_brunel.py",
    "tests/test_self_referential_rust_python_parity.py",
    "tests/test_sfa_rust_python_parity.py",
    "tests/test_sherman_rinzel_keizer_rust_python_parity.py",
    "tests/test_sigma_delta_engine_binding_allocation.py",
    "tests/test_sigma_delta_engine_binding_configuration.py",
    "tests/test_sigma_delta_engine_binding_inputs.py",
    "tests/test_sigma_delta_engine_binding_serialization.py",
    "tests/test_softmax_attention_rtl_cosim.py",
    "tests/test_spade_engine_binding.py",
    "tests/test_spike_stats_sorting_quality_rust_parity.py",
    "tests/test_spinnaker_lif_rust_python_parity.py",
    "tests/test_stimulus_engine_binding.py",
    "tests/test_stochastic_attention_engine_binding_runtime.py",
    "tests/test_stochastic_graph_engine_binding_runtime.py",
    "tests/test_stochastic_sweep.py",
    "tests/test_power_capture.py",
    "tests/test_studio_equation_ir.py",
    "tests/test_studio_equation_ir_http.py",
    "tests/test_studio_equation_ir_process.py",
    "tests/test_studio_resource_feedback.py",
    "tests/test_studio_rust_integration_ei_network.py",
    "tests/test_surrogate_adaptive_resonator_rust_python_parity.py",
    "tests/test_surrogate_lif_gradient_at_the_pre_reset_membrane.py",
    "tests/test_surrogate_parameters_refused.py",
    "tests/test_surrogates_engine_binding.py",
    "tests/test_synapse_engine_parity.py",
    "tests/test_temporal_engine_binding.py",
    "tests/test_terman_wang_engine_binding.py",
    "tests/test_typed_register_evidence_packet.py",
    "tests/test_variability_engine_binding.py",
    "tests/test_waveform_engine_binding.py",
    "tests/test_wide_exprel.py",
    "tests/test_wide_function_units.py",
    "tests/test_wilson_cowan_engine_binding.py",
    "tests/test_wilson_hr_engine_binding.py",
    "tests/test_wong_wang_parity.py",
)


def _requires_engine(path: Path, source: str) -> bool:
    """Parse only possible consumers, including identifiers Python normalises."""
    if "require_engine" not in unicodedata.normalize("NFKC", source):
        return False
    tree = ast.parse(source, filename=str(path))
    return any(
        module_gate(tree, index, path) == "require_engine" for index in range(len(tree.body))
    )


def _guarded_paths(root: Path) -> set[str]:
    """Read tracked tests, taking partially staged files directly from the index."""
    pattern = ":(glob)tests/**/test_*.py"
    tracked = git_bytes(root, "ls-files", "--stage", "-z", "--", pattern)
    unstaged = git_bytes(root, "diff", "--name-only", "-z", "--", pattern)
    partial = set(unstaged.decode("utf-8").split("\0"))
    guarded = set()
    for entry in tracked.decode("utf-8").split("\0")[:-1]:
        metadata, name = entry.split("\t", 1)
        mode, _, stage = metadata.split()
        if mode not in {"100644", "100755"} or stage != "0":
            raise PolicyError(f"Expected a regular, resolved test file: {name}")
        path = root / name
        raw = git_bytes(root, "show", f":{name}") if name in partial else path.read_bytes()
        try:
            source = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise PolicyError(f"Expected UTF-8 test source: {name}") from exc
        if _requires_engine(path, source):
            guarded.add(name)
    return guarded


def main() -> int:
    """Compare the staged engine requirements with the reviewed inventory.

    Returns
    -------
    int
        Zero for exact agreement, one for drift or two for an unreadable input.
    """
    try:
        guarded = _guarded_paths(Path.cwd())
    except (OSError, PolicyError, SyntaxError, UnicodeDecodeError) as exc:
        print(f"Cannot check engine requirements: {exc}", file=sys.stderr)
        return 2
    pinned = set(GUARDED_BINDING_FILES)
    if len(pinned) != len(GUARDED_BINDING_FILES) or len(pinned) != EXPECTED_BINDINGS:
        print(f"Expected {EXPECTED_BINDINGS} distinct engine binding tests.", file=sys.stderr)
        return 1
    if guarded != pinned:
        print(
            "Update tests/engine_gate_inventory.py to match the staged require_engine calls.\n"
            f"Unlisted tests: {sorted(guarded - pinned)}\n"
            f"Listed without a gate: {sorted(pinned - guarded)}",
            file=sys.stderr,
        )
        return 1
    print(f"Verified {len(guarded)} engine binding tests.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
