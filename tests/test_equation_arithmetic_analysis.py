# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Bounds and witnesses at signed arithmetic conversions

"""Validate the public arithmetic report against exact signed-code calculations."""

from __future__ import annotations

from fractions import Fraction
import json

import pytest

from sc_neurocore.compiler.arithmetic_analysis import ArithmeticAnalysis, analyse_arithmetic
from sc_neurocore.compiler.q_format import QFormat
from sc_neurocore.neurons.equation_builder import EquationNeuron

_Q = QFormat(8, 8)


def _map(text: str, lo: int, hi: int, *, rounding: str = "truncate") -> ArithmeticAnalysis:
    """Analyse one map on inclusive raw input codes."""
    return analyse_arithmetic(
        EquationNeuron({"v": text}, method="map"),
        _Q,
        bounds={"I": (lo / 256, hi / 256)},
        rounding=rounding,
    )


@pytest.mark.parametrize(
    ("expr", "lo", "hi", "operation", "bits"),
    [
        ("10 * I", -3276, 3276, "product", 20),
        ("I ** 2", -2896, 2896, "square", 24),
        ("I * I", -2896, 2896, "square", 24),
        ("I + 100", -32768, 7167, "writeback", 17),
    ],
)
def test_last_fitting_and_first_lost_codes(
    expr: str, lo: int, hi: int, operation: str, bits: int
) -> None:
    """Check the signed endpoints, minimum width and the wider supported candidate."""
    full = _map(expr, -32768, 32767)
    assert full.verdict == "possible_loss" and not full.witness
    assert full.wider_bits == 24
    (loss,) = full.losses
    assert loss.operation == operation and loss.required_bits == bits
    assert (loss.line, loss.column, loss.end_line, loss.end_column) == (1, 0, 1, len(expr))
    if operation == "square":
        assert loss.before == (0, 4194304)
    with pytest.raises(ValueError, match="possible_loss"):
        full.require_fit()
    fits = _map(expr, lo, hi)
    assert fits.verdict == "proven_fit" and not fits.losses
    fits.require_fit()
    for code in (lo - 1, hi + 1):
        if code >= -32768:
            bad = _map(expr, code, code)
            assert bad.verdict == "witnessed_loss"
            assert bad.witness == {"v": 0, "I": code}
            (found,) = bad.witnessed_losses
            assert found.after == bad.next_state["v"]
            assert found.policy == ("saturate" if operation == "writeback" else "wrap")
            assert found.before[0] == found.before[1]
            assert found.required_bits == 17
            with pytest.raises(ValueError, match="witnessed_loss"):
                bad.require_fit()


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("(I + 100) - 100", (-32768, 32767)),
        ("((I + 100) - (I + 100))", (0, 0)),
        ("clip(I + 100, -10, 10)", (-2560, 2560)),
        ("clip(I, 20, 10)", (2560, 2560)),
        ("min(max(I + 100, -10), 10)", (-2560, 2560)),
        ("+I if I < 0 else -I", (-32768, 0)),
        ("10 * I if -12 <= I <= 12 else 0", (-30720, 30720)),
        ("10 * I if I < -12 and I >= -12 else I", (-32768, 32767)),
        ("0 if I < -12 or I > 12 else 10 * I", (-30720, 30720)),
        ("I if I >= I else I + 100", (-32768, 32767)),
        ("I + 100 if I < I else I", (-32768, 32767)),
        ("(I < 0) * 2", (0, 512)),
        ("True if I < 0 else False", (0, 256)),
        ("I if 5 < 2 < 3 else 1", (256, 256)),
        ("I if I < I and 2 * I > 0 else 1", (256, 256)),
        ("1 if (I < 0 if I < 1 else I > 0) else 0", (0, 256)),
        ("I if I else 0", (-32768, 32767)),
        ("abs(I) if -100 < I < 100 else 0", (0, 25599)),
        ("I // 2", (-16384, 16128)),
        ("I % 3", (0, 767)),
    ],
)
def test_wide_intermediates_and_selected_paths(expr: str, expected: tuple[int, int]) -> None:
    """No loss arises from a wide sum that cancels, a clip or a dead branch."""
    result = _map(expr, -32768, 32767)
    assert result.verdict == "proven_fit"
    assert result.next_state["v"] == expected


def test_disjoint_correlated_domains_and_named_constants() -> None:
    """Keep each box independent when a live multiplier is small on only one side."""
    neuron = EquationNeuron({"v": "gain * I"}, parameters={"gain": 1}, method="map")
    assert analyse_arithmetic(neuron, _Q).verdict == "proven_fit"
    any_gain = analyse_arithmetic(neuron, _Q, param_ports=["gain"])
    assert any_gain.verdict == "possible_loss"
    assert any_gain.inputs["gain"] == (-32768, 32767)
    for gain, drive in [(10, -12), (1, 120)]:
        bounds = {"gain": (gain, gain), "I": (drive, drive)}
        result = analyse_arithmetic(neuron, _Q, param_ports=["gain"], bounds=bounds)
        result.require_fit()
        assert result.next_state["v"] == (gain * drive * 256,) * 2
    mixed = analyse_arithmetic(
        neuron, _Q, param_ports=["gain"], bounds={"gain": (1, 10), "I": (-12, 120)}
    )
    assert mixed.verdict == "possible_loss"
    assert _map("pi if pi < I else I", -32768, 32767).next_state["v"] == (-32768, 804)


@pytest.mark.parametrize(
    ("mode", "expected"), [("truncate", (-2, 1)), ("nearest", (-2, 2)), ("bankers", (-2, 2))]
)
def test_half_codes_on_both_sides_of_zero(mode: str, expected: tuple[int, int]) -> None:
    """Products round according to the circuit, including the even and away ties."""
    assert _map("I * 0.5", -3, 3, rounding=mode).next_state["v"] == expected
    one = _map("I * 0.5", -1, 1, rounding=mode)
    assert one.next_state["v"] == {"nearest": (-1, 1), "bankers": (0, 0), "truncate": (-1, 0)}[mode]


def test_reciprocal_and_quotient_are_distinct_operations() -> None:
    """A literal uses the encoded reciprocal while a live divisor truncates to zero."""
    assert _map("I / 3", -3072, -3072).next_state["v"] == (-1020, -1020)
    model = EquationNeuron({"v": "I / d"}, parameters={"d": 3}, method="map")
    assert analyse_arithmetic(model, _Q, bounds={"I": (-12, -12)}).next_state["v"] == (-1024, -1024)
    unproven = analyse_arithmetic(model, _Q, param_ports=["d"])
    assert unproven.verdict == "unknown" and not unproven.witnessed_losses
    with pytest.raises(ValueError, match="divisor may encode zero"):
        unproven.require_fit()
    for value, sign in ((0.5, 1), (-0.5, -1)):
        report = analyse_arithmetic(
            model, _Q, param_ports=["d"], bounds={"d": (value, value), "I": (100, 100)}
        )
        (division,) = report.witnessed_losses
        assert division.operation == "quotient"
        assert division.before == (sign * 51200,) * 2
    guarded = _map("1 / I if I > 1 else 0", -32768, 32767)
    guarded.require_fit()
    assert guarded.next_state["v"] == (0, 255)


def test_unit_results_and_input_conversions_are_separate() -> None:
    """A call can receive a wrapped word even when its own result fits."""
    model = EquationNeuron({"v": "exp(I + 100)", "u": "I ** 0.5", "z": "hypot(3, 4)"}, method="map")
    report = analyse_arithmetic(model, _Q, bounds={"I": (64, 64)}, function_lowering="v2")
    (argument,) = report.witnessed_losses
    assert argument.expression == "I + 100" and argument.operation == "addition"
    assert argument.before == (41984, 41984) and argument.after == (-23552, -23552)
    assert report.next_state == {"v": (0, 0), "u": (2048, 2048), "z": (1280, 1280)}
    assert report.wider_bits == 24
    assert report.function_lowering == "v2"


def test_dynamic_and_literal_powers_consume_distinct_operands() -> None:
    """Bound an unknown power output as a full word and replay fixed input codes."""
    model = EquationNeuron({"v": "I ** p", "z": "I ** 1.5"}, method="map", parameters={"p": 1.5})
    full = analyse_arithmetic(model, _Q, param_ports=["p"], function_lowering="v2")
    assert full.next_state == {"v": (-32768, 32767), "z": (-32768, 32767)}
    varying = analyse_arithmetic(
        model, _Q, bounds={"I": (1, 1)}, param_ports=["p"], function_lowering="v2"
    )
    assert varying.next_state == {"v": (-32768, 32767), "z": (256, 256)}
    point = analyse_arithmetic(model, _Q, bounds={"I": (1, 1)}, function_lowering="v2")
    assert point.next_state == {"v": (256, 256), "z": (256, 256)}
    point.require_fit()


def test_products_are_checked_before_rounding_and_between_powers() -> None:
    """The narrowed first product matters even when a subsequent factor is zero."""
    wide = _map("(I + 100) * (I + 100)", 25600, 25600)
    first = wide.witnessed_losses[0]
    assert first.operation == "wide product" and first.before == (2621440000,) * 2
    assert first.width == first.required_bits - 1 == 32 and first.fraction == 16
    zero = _map("I ** 3 * 0", 5120, 5120)
    assert zero.verdict == "witnessed_loss"
    assert [loss.operation for loss in zero.losses] == ["square", "product"]
    assert zero.next_state["v"] == (0, 0)
    assert _map("I ** 2", -2560, -512).next_state["v"] == (1024, 25600)


def test_signed_word_is_lossless_across_json_and_can_exhaust_supported_widths() -> None:
    """Keep every bit in a 64-bit client report including the extra result bit."""
    maximum = 2**63 - 1
    model = EquationNeuron({"v": "I + 1"}, method="map")
    report = analyse_arithmetic(model, QFormat(64, 0), bounds={"I": (maximum, maximum)})
    assert report.wider_bits is None
    data = json.loads(json.dumps(report.to_public_dict()))
    assert data["inputs"]["I"] == [str(maximum)] * 2
    assert data["witness"]["I"] == str(maximum)
    assert data["losses"][0]["before"] == [str(2**63)] * 2
    assert data["losses"][0]["after"] == [str(maximum)] * 2
    assert data["losses"][0]["required_bits"] == 65


@pytest.mark.parametrize(
    "interval", [(1, 0), (float("nan"), 2), (0, float("inf")), (-129, 0), (0, 128)]
)
def test_invalid_input_declarations_are_refused(interval: tuple[float, float]) -> None:
    """Reject invalid reals rather than silently moving them to the closest rail."""
    model = EquationNeuron({"v": "I"}, method="map")
    with pytest.raises(ValueError, match="endpoints"):
        analyse_arithmetic(model, _Q, bounds={"I": interval})


def test_admission_precedes_proof_and_keeps_exact_endpoint_rounding() -> None:
    """Check port ownership and fixed-point admission independently of the datapath."""
    model = EquationNeuron({"v": "I * k"}, method="map", parameters={"k": 1})
    with pytest.raises(ValueError, match="declared parameter port"):
        analyse_arithmetic(model, _Q, bounds={"k": (0, 2)})
    with pytest.raises(ValueError, match="reset check"):
        analyse_arithmetic(model, _Q, from_reset=True, bounds={"I": (0, 0)})
    with pytest.raises(ValueError, match="outside signed"):
        analyse_arithmetic(EquationNeuron({"v": "140"}, method="map"), _Q)
    with pytest.raises(ValueError, match="overflow policy"):
        analyse_arithmetic(model, _Q, overflow="clip")
    with pytest.raises(ValueError, match="rounding"):
        analyse_arithmetic(model, _Q, rounding="stochastic")
    with pytest.raises(ValueError, match="up to 64"):
        analyse_arithmetic(model, QFormat(64, 1))
    report = analyse_arithmetic(model, _Q, bounds={"I": (Fraction(-3, 512), Fraction(1, 512))})
    assert report.inputs["I"] == (-2, 0)


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        ("gain * I", "unbound equation name"),
        ("I.real", "unsupported arithmetic expression"),
        ("v == I", "fixed-point comparisons"),
    ],
)
def test_non_hardware_expressions_cannot_receive_a_proof(source: str, reason: str) -> None:
    """The floating model accepts expressions without a fixed-point interpretation."""
    model = EquationNeuron({"v": source}, method="map")
    with pytest.raises(ValueError, match=reason):
        analyse_arithmetic(model, _Q)


def test_a_call_without_a_table_needs_the_function_units() -> None:
    """The tables hold no hypot, so only the default units can receive an analysis."""
    model = EquationNeuron({"v": "hypot(I, v)"}, method="map")
    with pytest.raises(ValueError, match="requires function_lowering"):
        analyse_arithmetic(model, _Q, function_lowering="lut-v1")
    assert (
        analyse_arithmetic(model, _Q).next_state["v"]
        == analyse_arithmetic(model, _Q, function_lowering="v2").next_state["v"]
    )


def test_an_edited_model_does_not_reuse_a_previous_arithmetic_decision() -> None:
    """After an editor changes the expression, read the new source before claiming fit."""
    model = EquationNeuron({"v": "I"}, method="map")
    analyse_arithmetic(model, _Q).require_fit()
    model.equations["v"] = "I & 3"
    with pytest.raises(ValueError, match="unsupported arithmetic operation"):
        analyse_arithmetic(model, _Q)


def test_missing_function_bound_is_unknown_even_for_a_single_input() -> None:
    """An unrecognised function can have its own conversions inside the call."""
    model = EquationNeuron({"v": "gain(I)"}, method="map")
    report = analyse_arithmetic(model, _Q, from_reset=True)
    assert report.verdict == "unknown" and not report.witnessed_losses
    assert report.next_state["v"] == (-32768, 32767)
    with pytest.raises(ValueError, match="uses gain"):
        report.require_fit()


def test_a_wider_word_must_support_the_selected_functions_too() -> None:
    """Hypot can run at 32 bits but the wider function library does not supply it."""
    model = EquationNeuron({"v": "hypot(3, 4) + 10 * I"}, method="map")
    report = analyse_arithmetic(
        model, QFormat(16, 16), function_lowering="v2", bounds={"I": (10000, 10000)}
    )
    assert report.verdict == "witnessed_loss"
    assert report.witnessed_losses[0].required_bits == 34
    assert report.wider_bits is None
