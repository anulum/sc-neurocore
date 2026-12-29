# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Engine requirement gate contract

"""The engine import gate skips only on genuine absence and never masks CI.

Enforced here: the helper's four behaviours (present, genuinely
absent, present-but-broken, broken dependency), the hosted-CI
requirement export parsed from the workflow YAML, an AST order-aware
sweep proving every module-level engine import sits behind a gate call
that precedes it, a pinned inventory of the gated binding files, and
isolated subprocess proofs that an engine-less environment collects
the binding modules as skips while a broken extension stays a hard
collection error.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.engine_gate_provenance import gate_has_trusted_binding
from tests.engine_requirement import ENGINE_EXTENSION_MODULE, require_engine
from tools.ci_workflow_inventory import ci_workflow_envs

_ROOT = Path(__file__).resolve().parents[1]

# Pinned inventory of binding-test modules gated by require_engine().
# A file may leave this tuple only by deliberately changing its guard
# (for example to pytest.importorskip) — never by silently dropping it.
_GUARDED_BINDING_FILES = (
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


def _is_engine_name(name: str) -> bool:
    return name == "sc_neurocore_engine" or name.startswith("sc_neurocore_engine.")


def _call_imports_engine_module(node: ast.Call) -> bool:
    """Return whether a call is importlib.import_module('sc_neurocore_engine…')."""
    func = node.func
    named = (isinstance(func, ast.Attribute) and func.attr == "import_module") or (
        isinstance(func, ast.Name) and func.id == "import_module"
    )
    if not named or not node.args:
        return False
    argument = node.args[0]
    return (
        isinstance(argument, ast.Constant)
        and isinstance(argument.value, str)
        and _is_engine_name(argument.value)
    )


def _call_is_gate(node: ast.Call) -> bool:
    """Return whether a call is require_engine(...) or an engine importorskip."""
    func = node.func
    if isinstance(func, ast.Name) and func.id == "require_engine":
        return True
    if isinstance(func, ast.Attribute) and func.attr == "require_engine":
        return True
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "importorskip"
        and bool(node.args)
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
        and _is_engine_name(node.args[0].value)
    )


class _ModuleLevelEngineScan(ast.NodeVisitor):
    """Module-execution-time engine usage: gate lines and engine imports.

    Visits everything that executes while the module is imported —
    every compound-statement body and header expression (``for``,
    ``while``, ``if``, ``match``, ``with`` items, ``try`` incl.
    ``except*``, class bodies, assignments, calls) — and skips descent
    ONLY into function and lambda BODIES, whose decorators, argument
    defaults, and annotations still execute at import time and stay
    scanned. Sibling nodes always continue. An engine import inside a
    ``try`` whose handlers catch ``ImportError``/``ModuleNotFoundError``
    (or broader) counts as guarded by construction.
    """

    def __init__(self) -> None:
        self.gate_line: int | None = None
        self.require_engine_line: int | None = None
        self.engine_imports: list[tuple[int, bool]] = []
        self._guard_depth = 0

    def _record_gate(self, lineno: int, *, is_require_engine: bool) -> None:
        self.gate_line = lineno if self.gate_line is None else min(self.gate_line, lineno)
        if is_require_engine:
            self.require_engine_line = (
                lineno
                if self.require_engine_line is None
                else min(self.require_engine_line, lineno)
            )

    @staticmethod
    def _try_guards_imports(node: ast.Try | ast.TryStar) -> bool:
        for handler in node.handlers:
            if handler.type is None:
                return True
            names = []
            for expression in (
                handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
            ):
                if isinstance(expression, ast.Name):
                    names.append(expression.id)
                elif isinstance(expression, ast.Attribute):
                    names.append(expression.attr)
            if any(
                name in ("ImportError", "ModuleNotFoundError", "Exception", "BaseException")
                for name in names
            ):
                return True
        return False

    def _visit_import_time_parts_of_callable(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda
    ) -> None:
        """Scan the parts of a def/lambda that run at definition time."""
        for decorator in getattr(node, "decorator_list", []):
            self.visit(decorator)
        arguments = node.args
        for default in arguments.defaults:
            self.visit(default)
        for kw_default in arguments.kw_defaults:
            if kw_default is not None:
                self.visit(kw_default)
        for argument in [
            *arguments.posonlyargs,
            *arguments.args,
            *arguments.kwonlyargs,
            *([arguments.vararg] if arguments.vararg else []),
            *([arguments.kwarg] if arguments.kwarg else []),
        ]:
            if argument.annotation is not None:
                self.visit(argument.annotation)
        returns = getattr(node, "returns", None)
        if returns is not None:
            self.visit(returns)
        # The body is deliberately NOT visited: it runs post-collection.

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_import_time_parts_of_callable(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_import_time_parts_of_callable(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._visit_import_time_parts_of_callable(node)

    def visit_Import(self, node: ast.Import) -> None:
        if any(_is_engine_name(alias.name) for alias in node.names):
            self.engine_imports.append((node.lineno, self._guard_depth > 0))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module is not None and _is_engine_name(node.module):
            self.engine_imports.append((node.lineno, self._guard_depth > 0))

    def _visit_try_like(self, node: ast.Try | ast.TryStar) -> None:
        guards = self._try_guards_imports(node)
        if guards:
            self._guard_depth += 1
        for child in node.body:
            self.visit(child)
        if guards:
            self._guard_depth -= 1
        for handler in node.handlers:
            for child in handler.body:
                self.visit(child)
        for child in node.orelse:
            self.visit(child)
        for child in node.finalbody:
            self.visit(child)

    def visit_Try(self, node: ast.Try) -> None:
        self._visit_try_like(node)

    def visit_TryStar(self, node: ast.TryStar) -> None:
        self._visit_try_like(node)

    def visit_Call(self, node: ast.Call) -> None:
        if _call_is_gate(node):
            func = node.func
            is_require = (isinstance(func, ast.Name) and func.id == "require_engine") or (
                isinstance(func, ast.Attribute) and func.attr == "require_engine"
            )
            self._record_gate(node.lineno, is_require_engine=is_require)
        elif _call_imports_engine_module(node):
            self.engine_imports.append((node.lineno, self._guard_depth > 0))
        self.generic_visit(node)


def _statement_unconditional_gate(statement: ast.stmt) -> tuple[bool, bool]:
    """Classify a TOP-LEVEL statement as an unconditional gate.

    Returns ``(is_gate, is_require_engine)``. Only two dominant forms
    count — a bare expression statement or a plain assignment whose
    VALUE IS the gate call itself (``require_engine(...)`` or an
    engine ``pytest.importorskip``). A call nested anywhere deeper
    (conditional expressions, boolean short-circuits, compound-
    statement bodies, handlers) does not dominate module execution and
    is deliberately not a gate.
    """
    value: ast.expr | None = None
    if isinstance(statement, (ast.Expr, ast.Assign, ast.AnnAssign)):
        value = statement.value
    if value is None or not isinstance(value, ast.Call) or not _call_is_gate(value):
        return False, False
    func = value.func
    is_require = (isinstance(func, ast.Name) and func.id == "require_engine") or (
        isinstance(func, ast.Attribute) and func.attr == "require_engine"
    )
    return True, is_require


class _DominanceAnalysis:
    """Dominance-ordered module analysis of gates and engine imports."""

    def __init__(self, tree: ast.Module, source_path: Path | None = None) -> None:
        self.gate_index: int | None = None
        self.gate_line: int | None = None
        self.require_engine_gate_line: int | None = None
        # (top-level statement index, import lineno) of unguarded imports.
        self.unguarded: list[tuple[int, int]] = []
        for index, statement in enumerate(tree.body):
            is_gate, is_require = _statement_unconditional_gate(statement)
            if is_gate and source_path is not None:
                is_gate = gate_has_trusted_binding(tree, index, source_path)
                is_require = is_require and is_gate
            if is_gate and self.gate_index is None:
                self.gate_index = index
                self.gate_line = statement.lineno
            if is_gate and is_require and self.require_engine_gate_line is None:
                self.require_engine_gate_line = statement.lineno
            scan = _ModuleLevelEngineScan()
            scan.visit(statement)
            for lineno, guarded in scan.engine_imports:
                if not guarded:
                    self.unguarded.append((index, lineno))

    def first_undominated_import_line(self) -> int | None:
        """First unguarded engine import NOT dominated by the gate.

        Ordering is by top-level statement index — never by inner line
        numbers — so an import nested inside a compound statement is
        dominated only when the gate's statement strictly precedes the
        import's enclosing top-level statement.
        """
        for index, lineno in sorted(self.unguarded):
            if self.gate_index is None or self.gate_index >= index:
                return lineno
        return None


def _analyse(path: Path) -> _DominanceAnalysis:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return _DominanceAnalysis(tree, source_path=path)


def _module_level_engine_analysis(path: Path) -> tuple[int | None, int | None]:
    """Return (unconditional gate lineno, first UNDOMINATED unguarded import)."""
    analysis = _analyse(path)
    return analysis.gate_line, analysis.first_undominated_import_line()


def test_require_engine_returns_the_compiled_extension_when_present() -> None:
    """An installed engine yields the compiled extension module itself."""
    module = require_engine()
    assert module.__name__ == ENGINE_EXTENSION_MODULE


def _ask_gate(
    module: str, *, folder: Path, required: bool = False
) -> subprocess.CompletedProcess[str]:
    """Call the gate for one module in an interpreter of its own that also sees ``folder``."""
    env = {k: v for k, v in os.environ.items() if k != "SC_NEUROCORE_REQUIRE_ENGINE"}
    env["PYTHONPATH"] = os.pathsep.join([str(folder), str(_ROOT)])
    if required:
        env["SC_NEUROCORE_REQUIRE_ENGINE"] = "1"
    code = (
        "import sys; from tests.engine_requirement import require_engine; "
        "require_engine(sys.argv[1])"
    )
    return subprocess.run(
        [sys.executable, "-c", code, module],
        cwd=folder,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _package(folder: Path, name: str, source: str = "") -> Path:
    """Create an importable package without a compiled extension."""
    package = folder / name
    package.mkdir()
    (package / "__init__.py").write_text(source, encoding="utf-8")
    return package


def test_require_engine_skips_when_the_extension_is_genuinely_absent(tmp_path: Path) -> None:
    """A pure-Python package without the compiled extension must skip."""
    _package(tmp_path, "engine_without_extension")
    asked = _ask_gate("engine_without_extension.extension", folder=tmp_path)
    assert asked.returncode == 1
    assert asked.stderr.splitlines()[-1] == (
        "Skipped: compiled engine module 'engine_without_extension.extension' is not installed"
    )


def test_require_engine_skips_when_the_package_itself_is_absent(tmp_path: Path) -> None:
    """A missing engine package skips the calling module outside hosted CI."""
    asked = _ask_gate("engine_that_does_not_exist.extension", folder=tmp_path)
    assert asked.returncode == 1
    assert asked.stderr.splitlines()[-1] == (
        "Skipped: compiled engine module 'engine_that_does_not_exist.extension' is not installed"
    )


def test_require_engine_hard_fails_on_a_present_but_broken_extension(tmp_path: Path) -> None:
    """A present extension that cannot load must never be skipped away."""
    package = _package(tmp_path, "engine_with_broken_extension")
    (package / "extension.py").write_text(
        'raise ImportError("extension present but failed to load")', encoding="utf-8"
    )
    asked = _ask_gate("engine_with_broken_extension.extension", folder=tmp_path)
    assert asked.returncode == 1
    assert asked.stderr.splitlines()[-1] == "ImportError: extension present but failed to load"


def test_require_engine_hard_fails_on_a_broken_transitive_dependency(tmp_path: Path) -> None:
    """An absent third-party dependency is a broken environment, not a skip."""
    _package(tmp_path, "engine_with_missing_dependency", "import dependency_not_installed_anywhere")
    asked = _ask_gate("engine_with_missing_dependency.extension", folder=tmp_path)
    assert asked.returncode == 1
    assert asked.stderr.splitlines()[-1] == (
        "ModuleNotFoundError: No module named 'dependency_not_installed_anywhere'"
    )


def test_require_engine_hard_fails_when_ci_requires_the_engine(tmp_path: Path) -> None:
    """The hosted requirement turns genuine absence into an import error."""
    asked = _ask_gate("engine_that_does_not_exist.extension", folder=tmp_path, required=True)
    assert asked.returncode == 1
    assert asked.stderr.splitlines()[-1] == (
        "ModuleNotFoundError: No module named 'engine_that_does_not_exist'"
    )


def test_hosted_ci_exports_the_engine_requirement_at_workflow_level() -> None:
    """The workflow-level env block must force the hard-fail path in CI."""
    envs = ci_workflow_envs()
    assert envs
    assert all(env.get("SC_NEUROCORE_REQUIRE_ENGINE") == "1" for env in envs.values())


def test_every_pinned_binding_file_gates_before_its_engine_import() -> None:
    """Dominance: an unconditional module-body gate precedes every import."""
    assert len(_GUARDED_BINDING_FILES) == 257
    for relative in _GUARDED_BINDING_FILES:
        analysis = _analyse(_ROOT / relative)
        assert analysis.require_engine_gate_line is not None, (
            f"{relative} lost its unconditional module-body require_engine gate"
        )
        undominated = analysis.first_undominated_import_line()
        assert undominated is None, (
            f"{relative} imports the engine on line {undominated} without being "
            "dominated by the unconditional gate"
        )


_SCANNER_COUNTEREXAMPLES = (
    (
        "for-body import",
        "for _ in range(1):\n    import sc_neurocore_engine as engine\n",
    ),
    (
        "while-body import",
        "while flag:\n    import sc_neurocore_engine\n",
    ),
    (
        "match-case import",
        "match value:\n    case 1:\n        import sc_neurocore_engine\n",
    ),
    (
        "with-context import_module",
        "import importlib\n"
        'with importlib.import_module("sc_neurocore_engine.sc_neurocore_engine") as engine:\n'
        "    pass\n",
    ),
    (
        "lambda then sibling import_module",
        "import importlib\n"
        "values = [(lambda: 0), "
        'importlib.import_module("sc_neurocore_engine.sc_neurocore_engine")]\n',
    ),
    (
        "lambda default executes at definition time",
        "import importlib\n"
        "f = lambda x="
        'importlib.import_module("sc_neurocore_engine.sc_neurocore_engine"): x\n',
    ),
)


@pytest.mark.parametrize(
    ("label", "source"), _SCANNER_COUNTEREXAMPLES, ids=[c[0] for c in _SCANNER_COUNTEREXAMPLES]
)
def test_scanner_detects_engine_imports_in_every_compound_position(label: str, source: str) -> None:
    """Executed regressions for the audited scanner false negatives."""
    scan = _ModuleLevelEngineScan()
    scan.visit(ast.parse(source))
    assert scan.engine_imports, f"scanner missed the engine import for: {label}"
    assert all(not guarded for _, guarded in scan.engine_imports)


def test_scanner_treats_import_guards_and_function_bodies_correctly() -> None:
    """try/except-ImportError marks guarded; function bodies never scan."""
    guarded = _ModuleLevelEngineScan()
    guarded.visit(
        ast.parse("try:\n    import sc_neurocore_engine\nexcept ImportError:\n    pass\n")
    )
    assert guarded.engine_imports == [(2, True)]

    function_body = _ModuleLevelEngineScan()
    function_body.visit(ast.parse("def helper():\n    import sc_neurocore_engine\n"))
    assert function_body.engine_imports == []

    ordered = _ModuleLevelEngineScan()
    ordered.visit(
        ast.parse(
            "from tests.engine_requirement import require_engine\n"
            "require_engine()\n"
            "import sc_neurocore_engine as engine\n"
        )
    )
    assert ordered.require_engine_line == 2
    assert ordered.engine_imports == [(3, False)]


_CONDITIONAL_GUARD_COUNTEREXAMPLES = (
    (
        "if-False guard never executes",
        "if False:\n    require_engine()\nimport sc_neurocore_engine\n",
    ),
    (
        "empty-for guard never executes",
        "for _ in []:\n    require_engine()\nimport sc_neurocore_engine\n",
    ),
    (
        "except-only guard never executes",
        "try:\n    pass\nexcept Exception:\n    require_engine()\nimport sc_neurocore_engine\n",
    ),
    (
        "gate after the import does not dominate",
        "import sc_neurocore_engine\nrequire_engine()\n",
    ),
    (
        "compound importing before a later gate is not dominated",
        "if flag:\n    import sc_neurocore_engine\nrequire_engine()\n",
    ),
)


@pytest.mark.parametrize(
    ("label", "source"),
    _CONDITIONAL_GUARD_COUNTEREXAMPLES,
    ids=[case[0] for case in _CONDITIONAL_GUARD_COUNTEREXAMPLES],
)
def test_conditional_or_late_guards_never_dominate(label: str, source: str) -> None:
    """Executed regressions for the audited conditional-guard false greens."""
    analysis = _DominanceAnalysis(ast.parse(source))
    assert analysis.first_undominated_import_line() is not None, (
        f"a non-dominating guard was accepted for: {label}"
    )


def test_unconditional_module_body_guards_dominate() -> None:
    """Direct top-level gate forms dominate every later engine import."""
    bare = _DominanceAnalysis(ast.parse("require_engine()\nimport sc_neurocore_engine\n"))
    assert bare.require_engine_gate_line == 1
    assert bare.first_undominated_import_line() is None

    assigned = _DominanceAnalysis(
        ast.parse("engine = require_engine()\nif flag:\n    import sc_neurocore_engine\n")
    )
    assert assigned.require_engine_gate_line == 1
    assert assigned.first_undominated_import_line() is None

    guarded_try_only = _DominanceAnalysis(
        ast.parse("try:\n    import sc_neurocore_engine\nexcept ImportError:\n    pass\n")
    )
    assert guarded_try_only.first_undominated_import_line() is None


def test_pinned_inventory_equals_the_derived_require_engine_set() -> None:
    """Exact set equality: silent additions fail exactly like removals."""
    derived = set()
    for path in sorted((_ROOT / "tests").rglob("test_*.py")):
        if path.name == Path(__file__).name:
            continue
        if _analyse(path).require_engine_gate_line is not None:
            derived.add(str(path.relative_to(_ROOT)))
    assert derived == set(_GUARDED_BINDING_FILES), (
        "require_engine-guarded set drifted from the pinned inventory; "
        f"unpinned additions: {sorted(derived - set(_GUARDED_BINDING_FILES))}; "
        f"missing from tree: {sorted(set(_GUARDED_BINDING_FILES) - derived)}"
    )


def test_no_test_module_imports_the_engine_before_a_gate() -> None:
    """AST sweep: every unguarded engine import is dominated by a gate."""
    offenders = []
    for path in sorted((_ROOT / "tests").rglob("test_*.py")):
        undominated = _analyse(path).first_undominated_import_line()
        if undominated is not None:
            offenders.append(f"{path.relative_to(_ROOT)}:{undominated}")
    assert offenders == [], f"engine imports not dominated by an unconditional gate: {offenders}"


def _subprocess_collect(
    test_file: str, *, shadow: str, require: bool
) -> subprocess.CompletedProcess[str]:
    """Collect one binding module with the engine shadowed away.

    The repository root ``conftest.py`` prepends ``bridge/`` to
    ``sys.path``, so path shadowing alone cannot hide the installed
    extension; instead an early-loaded ``-p`` plugin imports the shadow
    package before any conftest runs.
    """
    env = dict(os.environ)
    env.pop("SC_NEUROCORE_REQUIRE_ENGINE", None)
    env["PYTHONPATH"] = os.pathsep.join([shadow, str(_ROOT / "src")])
    if require:
        env["SC_NEUROCORE_REQUIRE_ENGINE"] = "1"
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "engine_shadow_plugin",
            "--collect-only",
            "-q",
            "--no-header",
            test_file,
        ],
        cwd=_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )


def _shadow_package(tmp_path: Path, *, broken_extension: bool) -> str:
    """Build an engine package without a working extension and import it before the real one.

    The package is imported from its folder like any other, so the import system knows it;
    Python 3.15 asks for that while it writes the traceback of a failed import.
    """
    package = tmp_path / "shadow" / "sc_neurocore_engine"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    if broken_extension:
        (package / "sc_neurocore_engine.py").write_text(
            'raise ImportError("extension present but failed to load")', encoding="utf-8"
        )
    (tmp_path / "engine_shadow_plugin.py").write_text(
        "import pathlib\n"
        "import sys\n"
        "\n"
        'sys.path.insert(0, str(pathlib.Path(__file__).parent / "shadow"))\n'
        "import sc_neurocore_engine\n",
        encoding="utf-8",
    )
    return str(tmp_path)


def test_engine_absent_environment_collects_binding_module_as_skip(tmp_path: Path) -> None:
    """Isolated proof: without the extension the module skips at collection."""
    shadow = _shadow_package(tmp_path, broken_extension=False)
    completed = _subprocess_collect(
        "tests/test_mckean_engine_binding.py", shadow=shadow, require=False
    )
    # Exit code 5 is pytest's "no tests collected" — the whole module
    # skipped cleanly; anything else is a collection failure.
    assert completed.returncode == 5, completed.stdout + completed.stderr
    assert "no tests collected" in completed.stdout
    assert "error" not in (completed.stdout + completed.stderr).lower()


def test_engine_broken_extension_is_a_hard_collection_error(tmp_path: Path) -> None:
    """Isolated proof: a present-but-broken extension must fail collection."""
    shadow = _shadow_package(tmp_path, broken_extension=True)
    completed = _subprocess_collect(
        "tests/test_mckean_engine_binding.py", shadow=shadow, require=False
    )
    assert completed.returncode != 0
    assert "failed to load" in completed.stdout + completed.stderr


def test_engine_absent_with_ci_requirement_is_a_hard_collection_error(
    tmp_path: Path,
) -> None:
    """Isolated proof: CI's requirement turns absence into a collection error."""
    shadow = _shadow_package(tmp_path, broken_extension=False)
    completed = _subprocess_collect(
        "tests/test_mckean_engine_binding.py", shadow=shadow, require=True
    )
    assert completed.returncode != 0
    assert "ModuleNotFoundError" in completed.stdout + completed.stderr
