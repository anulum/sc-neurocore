# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — What the RTL and bit-true lowering refuse rather than approximate

"""Expressions the RTL or the bit-true kernel cannot lower exactly are refused."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from sc_neurocore.compiler.c_expr_emitter import emit_c_expr
from sc_neurocore.compiler.c_fixed_emitter import emit_c_fixed_expr
from sc_neurocore.compiler.equation_compiler import compile_to_datapath, compile_to_verilog
from sc_neurocore.compiler.equation_ir_compiler import compile_to_ir
from sc_neurocore.compiler.expr_lut_tables import FUNCTION_ARITY, V2_ONLY_FUNCTIONS
from sc_neurocore.compiler.fixed_expression_ranges import expression_code_range
from sc_neurocore.compiler.hardware_numeric_contract import hardware_numeric_contract
from sc_neurocore.compiler.intelligence.bit_true_kernel import generate_bittrue_kernel_from_neuron
from sc_neurocore.compiler.q_format import QFormat
from sc_neurocore.compiler.verilog_compiler_config import Q88
from sc_neurocore.neurons.equation_builder import EquationNeuron
from sc_neurocore.neurons.universal_dsl import UniversalNeuron
from sc_neurocore.refusals import AuthoredRefusal
from tests.test_function_lowering_atan2_cosim import _rust_trace
from tests.test_function_lowering_v2_cosim import _traces
from tests.test_native_equation_division import _native_rtl, _word_trace
from tools.host_limits import time_limit


def _map(expression: str) -> EquationNeuron:
    """Build a single-state map with the expression under validation."""
    return EquationNeuron(equations={"x": expression}, method="map", dt=1.0)


@pytest.mark.parametrize("language", ["verilog", "c"])
def test_and_or_over_numbers_is_refused(language: str) -> None:
    """Python's ``a or b`` returns an operand, not a truth value."""
    neuron = _map("1.0 if (x or x > 1.0) else 0.0")
    with pytest.raises(ValueError, match="'and' / 'or' operands must be comparisons"):
        if language == "verilog":
            compile_to_verilog(neuron)
        else:
            generate_bittrue_kernel_from_neuron(neuron)


@pytest.mark.parametrize("language", ["verilog", "c"])
def test_a_truth_value_needs_a_format_that_holds_one(language: str) -> None:
    """A comparison used as a number needs 1.0, which Q1.15 cannot hold."""
    neuron = _map("x * (x > 0.0)")
    with pytest.raises(AuthoredRefusal, match=r"needs 1\.0, which Q1\.15 cannot hold"):
        if language == "verilog":
            compile_to_verilog(neuron, data_width=16, fraction=15)
        else:
            generate_bittrue_kernel_from_neuron(neuron, data_width=16, fraction=15)


def _balanced_sum(terms: int) -> str:
    """Write ``x + x + ...`` as a balanced tree, within the schema depth limit."""
    if terms == 1:
        return "x"
    half = terms // 2
    return f"({_balanced_sum(half)} + {_balanced_sum(terms - half)})"


def test_a_sum_the_wide_datapath_cannot_hold_exactly_is_refused() -> None:
    """At 8 bits the 16-bit datapath holds at most 255 word-sized terms."""
    with pytest.raises(AuthoredRefusal, match="sums 256 word-sized terms"):
        compile_to_verilog(_map(_balanced_sum(256)), data_width=8, fraction=4)
    compile_to_verilog(_map(_balanced_sum(255)), data_width=8, fraction=4)


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        ("x // 2.0", "positive integer power-of-two literal"),
        ("x // 3", "positive integer power-of-two literal"),
        ("x // 256", "exceeds fixed-point maximum"),
    ],
)
def test_the_kernel_refuses_the_floor_divisors_the_rtl_refuses(
    expression: str, message: str
) -> None:
    """Floor divisors the RTL refuses are refused by the kernel with the same message."""
    with pytest.raises(ValueError, match=message):
        emit_c_fixed_expr(expression, {"x": "s->x"}, {}, Q88(data_width=16, fraction=8))
    with pytest.raises(ValueError, match=message):
        compile_to_verilog(_map(expression))


def test_the_kernel_refuses_what_it_does_not_mirror() -> None:
    """A trial owns its RNG field and resetting sub-steps remain unsupported."""
    poisson = EquationNeuron(
        equations={"v": "-v + I"}, detection="poisson", probability_expression="sigmoid(v)"
    )
    assert "threshold_lfsr" in generate_bittrue_kernel_from_neuron(poisson)
    collision = EquationNeuron(
        {"threshold_lfsr": "I"}, detection="poisson", probability_expression="threshold_lfsr"
    )
    with pytest.raises(ValueError, match="threshold_lfsr.*collide"):
        generate_bittrue_kernel_from_neuron(collision)
    with pytest.raises(ValueError, match="requires a probability expression"):
        generate_bittrue_kernel_from_neuron(
            EquationNeuron({}, detection="poisson", probability_expression="")
        )
    with pytest.raises(ValueError, match="requires a rate expression"):
        generate_bittrue_kernel_from_neuron(
            EquationNeuron({}, detection="escape_rate", rate_expression="")
        )
    # Sub-steps are mirrored where the RTL lowers them (crossing, non-resetting) and
    # refused with the RTL's condition otherwise.
    resetting = EquationNeuron(
        equations={"v": "-v + I"},
        threshold="v > 1.0",
        reset={"v": "0.0"},
        substeps=4,
        dt=0.25,
    )
    with pytest.raises(ValueError, match="substeps > 1 only for edge-crossing"):
        generate_bittrue_kernel_from_neuron(resetting)


@pytest.mark.parametrize("language", ["c", "rust"])
def test_stochastic_kernel_requires_an_intact_random_stream(language: str) -> None:
    """Reject damaged model state before emitting an invalid reset literal."""
    model = EquationNeuron({}, detection="poisson", probability_expression="0.5")
    model._stochastic_rng = None
    with pytest.raises(ValueError, match="has no initial RNG seed"):
        generate_bittrue_kernel_from_neuron(model, language=language)


def test_operators_neither_lowering_supports_are_refused() -> None:
    """Shift operators are refused by both lowerings."""
    with pytest.raises(ValueError, match="Unsupported binary op: LShift"):
        emit_c_fixed_expr("x << 1", {"x": "s->x"}, {}, Q88(data_width=16, fraction=8))
    # The model checks its equations when it is made; this one was changed afterwards.
    model = _map("x / 2")
    model.equations["x"] = "x << 1"
    with pytest.raises(ValueError, match="Unsupported binary op: LShift"):
        compile_to_verilog(model)


@pytest.mark.parametrize("mode", ("lut-v1", "v2"))
def test_alpha_default_inhibitory_divisor_underflows(mode: str) -> None:
    """In Q8.8, the two reciprocal codes differ by 13 and 13 squared shifts to zero."""
    model = UniversalNeuron.from_schema("alpha").to_equation_neuron()
    message = r"equation v: divisor .*tau_inh.*encodes zero in Q8\.8"
    for emit in (compile_to_verilog, compile_to_datapath):
        with pytest.raises(AuthoredRefusal, match=message):
            emit(model, function_lowering=mode)
    for language in ("c", "rust"):
        with pytest.raises(AuthoredRefusal, match=message):
            generate_bittrue_kernel_from_neuron(model, language=language, function_lowering=mode)
    with pytest.raises(ValueError, match="equation v: divisor .*tau_inh.*may encode zero"):
        compile_to_ir(model, function_lowering=mode)
    report = hardware_numeric_contract(model, QFormat.from_string("Q8.8"), function_lowering=mode)
    assert report.arithmetic is None
    assert "encodes zero in Q8.8" in report.mirror_refusal


@pytest.mark.parametrize("fraction", (16, 32))
def test_alpha_retains_complete_state_and_spike_rows(fraction: int, tmp_path: Path) -> None:
    """The default alpha filter remains executable once its squared divisor survives."""
    model = UniversalNeuron.from_schema("alpha").to_equation_neuron()
    width, steps = 2 * fraction, 16
    direct, kernel = _traces(model, 1.0, width, fraction, steps)
    rust = _rust_trace(model, 1.0, width, fraction, steps, tmp_path)
    native = _native_rtl(model, "alpha_safe", width, fraction, "v2")
    replay = _word_trace(native, model, "alpha_safe", 1.0, steps, width, fraction, tmp_path)
    assert len(direct) == steps
    assert all(len(row) == 6 for row in direct)
    assert direct == kernel == rust == replay


@pytest.mark.parametrize("expression", ("I / 0", "I / tiny", "I / (a - a)", "I / (-tiny)"))
def test_encoded_zero_divisor_is_reported_before_emission(expression: str) -> None:
    """Refuse raw zero, lost constants, and cancellation at the exact source location."""
    model = EquationNeuron(
        {"v": expression}, parameters={"a": 1.0}, constants={"tiny": 0.0001}, method="map"
    )
    with pytest.raises(ValueError, match="equation v: divisor .* encodes zero"):
        compile_to_verilog(model)


def test_reset_divisor_is_checked() -> None:
    """Apply the same validation to event expressions and identify the reset target."""
    model = EquationNeuron(
        {"v": "I"}, threshold="v > 0", reset={"v": "1 / a"}, parameters={"a": 0.0}, method="map"
    )
    with pytest.raises(ValueError, match="reset v: divisor 'a' encodes zero"):
        generate_bittrue_kernel_from_neuron(model)


def test_literal_reciprocal_and_wide_sum_preserve_their_context() -> None:
    """The literal reciprocal and wide sum both survive a zero narrow encoding."""
    model = EquationNeuron(
        {"x": "I / 0.001", "y": "I / (a + a)"}, parameters={"a": -128.0}, method="map"
    )
    rtl, kernel = _traces(model, 1.0, 16, 8, 2)
    assert rtl == kernel == [["0", "-6144", "-1"]] * 2


def test_folded_divisor_can_be_streamed(tmp_path: Path) -> None:
    """Use a real port value for the folded divisor instead of the zero default."""
    model = EquationNeuron({"v": "I / gain"}, parameters={"gain": 0.0}, method="map")
    with pytest.raises(ValueError, match="divisor 'gain' encodes zero"):
        compile_to_datapath(model)
    rtl = compile_to_datapath(model, "live_gain", param_ports=("gain",))
    bench = """
module tb;
wire signed [15:0] next_v;
live_gain uut(.I_t(16'sd768), .P_GAIN(16'sd512), .v_reg(16'sd0), .v_next_out(next_v));
initial begin
    #1;
    $display("%0d", next_v);
end
endmodule
"""
    source = tmp_path / "live.sv"
    source.write_text(rtl + "\n" + bench)
    binary = tmp_path / "live"
    subprocess.run(["iverilog", "-g2012", "-o", binary, source], check=True, timeout=time_limit(30))
    result = subprocess.run(
        ["vvp", binary], check=True, capture_output=True, text=True, timeout=time_limit(30)
    )
    assert result.stdout.strip() == "384"


def test_cosimulation_cannot_discard_unknown_voltage() -> None:
    """An unsafe live input yields an unknown RTL word and must fail trace collection."""
    model = EquationNeuron({"v": "1 / I"}, method="map")
    with pytest.raises(ValueError, match=r"invalid trace observation at line 1: '0 x'"):
        _traces(model, 0.0, 16, 8, 2)


def test_indexing_is_a_caller_error_across_scalar_targets() -> None:
    """All scalar compilers refuse indexing and slicing before emitting source."""
    for expression in ("v[0]", "v[1:2]"):
        model = EquationNeuron({"v": expression}, method="map")
        for emit in (compile_to_verilog, compile_to_datapath, compile_to_ir):
            with pytest.raises(AuthoredRefusal, match="cannot index or slice"):
                emit(model)
        with pytest.raises(AuthoredRefusal, match="cannot index or slice"):
            emit_c_expr(expression, {"v"})
        for language in ("c", "rust"):
            with pytest.raises(AuthoredRefusal, match="cannot index or slice"):
                generate_bittrue_kernel_from_neuron(model, language=language)


def test_literal_divisor_refusals_across_fixed_targets() -> None:
    """Reject impossible periods, shifts and reciprocals before emitting a kernel."""
    for expression in (
        "v % v",
        "v % 0",
        "v % 0.001",
        "v % 128",
        "v // v",
        "v // 3",
        "v // 128",
        "v / 1e-320",
    ):
        model = EquationNeuron({"v": expression}, method="map")
        for emit in (compile_to_verilog, compile_to_datapath, compile_to_ir):
            with pytest.raises(AuthoredRefusal, match="(?i)divisor|reciprocal"):
                emit(model)
        for language in ("c", "rust"):
            with pytest.raises(AuthoredRefusal, match="(?i)divisor|reciprocal"):
                generate_bittrue_kernel_from_neuron(model, language=language)


def test_range_and_numeric_contract_refuse_reciprocal_overflow() -> None:
    """Never hand an infinite reciprocal to a fixed-point encoder during analysis."""
    for divisor, reason in (("1e-320", "non-finite reciprocal"), ("0", "literal 0")):
        expression = f"v / {divisor}"
        with pytest.raises(AuthoredRefusal, match=reason):
            expression_code_range(expression, 16, 8, variables={"v"})
        model = EquationNeuron({"v": expression}, method="map")
        with pytest.raises(AuthoredRefusal, match=reason):
            hardware_numeric_contract(model, QFormat.from_string("Q8.8"))


def test_signed_literal_division_matches_four_executable_targets(tmp_path: Path) -> None:
    """Check floor, positive remainder and reciprocal multiplication on a negative word.

    Parameters
    ----------
    tmp_path : Path
        Isolated build directory for Rust and native IR replay.
    """
    model = EquationNeuron({"x": "I // 2", "y": "I % 2.5", "z": "I / 0.5"}, method="map")
    current = -3.25
    direct, kernel = _traces(model, current, 16, 8, 2)
    rust = _rust_trace(model, current, 16, 8, 2, tmp_path)
    native = _native_rtl(model, "signed_period", 16, 8, "v2")
    replay = _word_trace(native, model, "signed_period", current, 2, 16, 8, tmp_path)
    assert direct == kernel == rust == replay == [["0", "-512", "448", "-1664"]] * 2


@pytest.mark.parametrize(
    ("expression", "reason"),
    [
        ("v != 0", "Unsupported comparison"),
        ("0 < v == 1", "Unsupported comparison"),
        ("not (v > 0)", "Unsupported unary op"),
        ("v or 1", "operands must be comparisons"),
        ("v > 0 and v", "operands must be comparisons"),
        ("v > 1j", "real numeric literals"),
        ("-1j", "real numeric literals"),
        ("None", "real numeric literals"),
        ("[v]", "scalar values"),
        ("(v, 1)", "scalar values"),
    ],
)
def test_scalar_predicate_refusals_across_compilers(expression: str, reason: str) -> None:
    """Refuse unsupported predicates and prevent silent literal replacement.

    Parameters
    ----------
    expression : str
        Right-hand side of the authored update.
    reason : str
        Common part of the diagnostic for each target.
    """
    neuron = EquationNeuron({"v": expression}, method="map")
    for emit in (compile_to_verilog, compile_to_datapath, compile_to_ir):
        with pytest.raises(AuthoredRefusal, match=reason):
            emit(neuron)
    with pytest.raises(AuthoredRefusal, match=reason):
        emit_c_expr(expression, {"v"})
    for language in ("c", "rust"):
        with pytest.raises(AuthoredRefusal, match=reason):
            generate_bittrue_kernel_from_neuron(neuron, language=language)


def test_cpp_distinguishes_a_boolean_target_limit_from_numeric_operands() -> None:
    """The C++ expression target accepts chained comparisons but lacks boolean joins."""
    assert " && " in emit_c_expr("0 < v < 1", {"v"})[0]
    with pytest.raises(AuthoredRefusal, match="not supported by this target"):
        emit_c_expr("v > 0 and v < 1", {"v"})


@pytest.mark.parametrize("name", sorted(V2_ONLY_FUNCTIONS))
def test_v2_only_functions_require_an_explicit_profile(name: str) -> None:
    """Check the default refusal and explicit opt-in across fixed-point targets.

    Parameters
    ----------
    name : str
        Function whose implementation requires the second lowering profile.
    """
    arguments = ", ".join(["x"] * FUNCTION_ARITY[name][0])
    model = _map(f"{name}({arguments})")
    reason = f"Function '{name}' needs function_lowering='v2'"
    for emit in (compile_to_verilog, compile_to_datapath, compile_to_ir):
        with pytest.raises(AuthoredRefusal, match=reason):
            emit(model)
        assert emit(model, function_lowering="v2")
    for language in ("c", "rust"):
        with pytest.raises(AuthoredRefusal, match=reason):
            generate_bittrue_kernel_from_neuron(model, language=language)
        assert generate_bittrue_kernel_from_neuron(model, language=language, function_lowering="v2")
