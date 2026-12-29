# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Integrator and event semantics of the fixed-point analysis

"""Exercise each integrator and the selected event paths through the public report."""

from __future__ import annotations

import json

import pytest

from sc_neurocore.compiler.arithmetic_analysis import analyse_arithmetic
from sc_neurocore.compiler.hardware_numeric_contract import hardware_numeric_contract
from sc_neurocore.compiler.q_format import QFormat
from sc_neurocore.neurons.equation_builder import EquationNeuron
from sc_neurocore.neurons.universal_dsl import UniversalNeuron

_Q = QFormat(8, 8)


def test_reset_check_preserves_the_denominator_refusal() -> None:
    """Never claim a viable circuit when the chosen word makes its divisor zero."""
    model = UniversalNeuron.from_schema("alpha").to_equation_neuron()
    result = hardware_numeric_contract(model, _Q)
    assert "encodes zero" in result.divisor_refusal
    assert result.arithmetic_analysis is None


def test_izhikevich_records_the_first_product_before_the_time_step() -> None:
    """Representable coefficients do not guarantee representable intermediates."""
    model = UniversalNeuron.from_schema("izhikevich").to_equation_neuron()
    assert hardware_numeric_contract(model, _Q).arithmetic_analysis is None
    contract = hardware_numeric_contract(model, QFormat(9, 7))
    assert contract.representable
    result = contract.arithmetic_analysis
    assert result is not None
    assert result.witness == {"v": -8320, "u": -1792, "I": 0}
    assert result.wider_bits == 24
    square, product, step = result.witnessed_losses
    assert square.expression == "v ** 2" and square.operation == "square"
    assert square.before == (540800, 540800) and square.after == (16512, 16512)
    assert product.before == (-41600, -41600) and product.after == (23936, 23936)
    assert step.stage == "euler time step" and step.policy == "wrap"
    assert result.next_state == {"v": (-29563, -29563), "u": (-1790, -1790)}
    assert contract.to_public_dict()["arithmetic_analysis"] == result.to_public_dict()
    assert "4225" in square.describe() and "129" in square.describe()
    wider = analyse_arithmetic(model, QFormat(17, 7), from_reset=True)
    wider.require_fit()
    coarse = analyse_arithmetic(model, QFormat(14, 5), from_reset=True)
    coarse.require_fit()
    assert coarse.next_state["v"] == (-3327, -3327)


@pytest.mark.parametrize(("mode", "y5_code"), [("lut-v1", -37117), ("v2", -33381)])
def test_jansen_rit_loses_gain_before_the_sigmoid(mode: str, y5_code: int) -> None:
    """Both circuits wrap the same gain before their different exponential units act."""
    model = UniversalNeuron.from_schema("jansen_rit").to_equation_neuron()
    contract = hardware_numeric_contract(model, QFormat(16, 16), function_lowering=mode)
    assert contract.representable
    report = contract.arithmetic_analysis
    assert report is not None and report.verdict == "witnessed_loss"
    product = report.witnessed_losses[0]
    assert product.location == "equation y5" and product.expression == "b_exc * b_rate * c4"
    assert product.policy == "wrap" and product.required_bits == 33
    assert product.before == (37125 << 16, 37125 << 16)
    assert product.after == (-28411 << 16, -28411 << 16)
    assert report.next_state["y5"] == (y5_code, y5_code)
    with pytest.raises(ValueError, match="37125"):
        report.require_fit()
    wider = analyse_arithmetic(model, QFormat(32, 32), function_lowering=mode, from_reset=True)
    wider.require_fit()
    assert wider.next_state["y5"][0] > 0


@pytest.mark.parametrize(
    ("policy", "output"), [("saturate", 32767), ("wrap", -14336), ("trap", -14336)]
)
def test_writeback_occurs_after_multiplication(policy: str, output: int) -> None:
    """A representable increment can still overflow the state accumulator."""
    neuron = EquationNeuron({"x": "100"}, state={"x": 100}, dt=1)
    result = analyse_arithmetic(neuron, _Q, overflow=policy, from_reset=True)
    (loss,) = result.witnessed_losses
    assert loss.stage == "euler accumulation" and loss.policy == policy
    assert loss.before == (51200, 51200)
    assert result.next_state["x"] == (output, output)


@pytest.mark.parametrize(("method", "y"), [("euler", 0), ("gauss_seidel", 2560)])
def test_ordered_update_changes_the_next_equation(method: str, y: int) -> None:
    """Gauss-Seidel reads the earlier commit, while Euler uses the common input."""
    model = EquationNeuron({"x": "10", "y": "x"}, dt=1, method=method)
    result = analyse_arithmetic(model, _Q, from_reset=True)
    result.require_fit()
    assert result.next_state == {"x": (2560, 2560), "y": (y, y)}


def test_exponential_euler_uses_the_actual_symbolic_jacobian() -> None:
    """Quantise the derivative separately from the diagonal correction."""
    model = EquationNeuron({"v": "I - v"}, state={"v": 2}, method="exp_euler", dt=1)
    result = analyse_arithmetic(model, _Q, from_reset=True)
    result.require_fit()
    assert result.next_state["v"] == (188, 188)
    structured = analyse_arithmetic(model, _Q, from_reset=True, function_lowering="v2")
    structured.require_fit()
    assert structured.next_state["v"] == (188, 188)
    steep = EquationNeuron({"v": "100 * v"}, method="exp_euler", dt=2)
    nonlinear = analyse_arithmetic(steep, _Q, from_reset=True)
    assert nonlinear.witnessed_losses[0].location == "jacobian v"


def test_rk4_narrows_stage_state_and_derivatives_before_commit() -> None:
    """An overflowing stage advance wraps even when final writeback saturates."""
    model = EquationNeuron({"v": "60"}, state={"v": 110}, dt=1, method="rk4")
    result = analyse_arithmetic(model, _Q, from_reset=True)
    assert [(item.stage, item.operation, item.policy) for item in result.witnessed_losses] == [
        ("rk4 k1 advance", "stage advance", "wrap"),
        ("rk4 k2 advance", "stage advance", "wrap"),
        ("rk4 k3 advance", "stage advance", "wrap"),
        ("rk4 accumulation", "writeback", "saturate"),
    ]
    assert result.next_state["v"] == (32767, 32767)
    coupled = EquationNeuron({"v": "v + 100"}, state={"v": 100}, dt=1, method="rk4")
    first = analyse_arithmetic(coupled, _Q, from_reset=True).witnessed_losses[0]
    assert (first.stage, first.operation, first.width) == ("rk4 k1", "addition", 16)


def test_threshold_reset_and_graded_output_read_the_same_candidate() -> None:
    """Even a held variable can change on a spike without mutating other reset inputs."""
    neuron = EquationNeuron(
        {"v": "I"},
        state={"held": 80, "v": 10},
        threshold="v > 0",
        reset={"held": "v_prev", "v": "held + 100"},
        spike_value="2 * held",
        method="map",
    )
    quiet = analyse_arithmetic(neuron, _Q, from_reset=True)
    quiet.require_fit()
    assert quiet.next_state == {"v": (0, 0), "held": (20480, 20480)}
    live = analyse_arithmetic(neuron, _Q, bounds={"v": (10, 10), "held": (80, 80), "I": (1, 1)})
    reset, graded = live.witnessed_losses
    assert reset.location == "reset v" and reset.policy == "saturate"
    assert graded.location == "spike value" and graded.policy == "wrap"
    assert live.next_state == {"v": (32767, 32767), "held": (2560, 2560)}
    both = analyse_arithmetic(neuron, _Q, bounds={"v": (10, 10), "held": (80, 80), "I": (-1, 1)})
    assert both.next_state == {"v": (-256, 32767), "held": (2560, 20480)}
    assert both.verdict == "possible_loss"


def test_crossing_history_and_previous_state_survive_substeps() -> None:
    """The first loss on the second advance precedes the macro event."""
    neuron = EquationNeuron(
        {"v": "v + 70"},
        method="map",
        threshold="v > v_prev",
        detection="crossing",
        spike_value="v_prev + 100",
        substeps=2,
    )
    result = analyse_arithmetic(neuron, _Q, from_reset=True)
    (loss,) = result.losses
    assert loss.substep == 2 and loss.location == "equation v"
    assert result.next_state["v"] == (32767, 32767)
    active = EquationNeuron(
        {"v": "v"},
        method="map",
        state={"v": 100},
        threshold="v > 0",
        detection="crossing",
        spike_value="10 * v",
    )
    analyse_arithmetic(active, _Q, from_reset=True).require_fit()
    assert analyse_arithmetic(active, _Q).verdict == "possible_loss"


def test_a_repeated_writeback_keeps_the_first_codes_and_the_whole_count() -> None:
    """Count rail crossings over a long transition without repeating the payload."""
    neuron = EquationNeuron(
        {"v": "v + 90 * I + 3"},
        state={"v": 100},
        method="map",
        threshold="v > v_prev",
        detection="crossing",
        substeps=10_000,
    )
    result = analyse_arithmetic(neuron, _Q, from_reset=True)
    (loss,) = result.witnessed_losses
    assert result.losses == (loss,)
    assert (loss.substep, loss.occurrences) == (10, 9991)
    assert loss.before == (130 * 256, 130 * 256)
    assert loss.after == result.next_state["v"] == (32767, 32767)
    assert loss.required_bits == loss.peak_required_bits == 17
    wire = json.dumps(result.to_public_dict(), allow_nan=False)
    assert len(wire) < 4096
    (item,) = json.loads(wire)["losses"]
    assert item["occurrences"] == 9991
    assert "First of 9991 occurrences" in item["description"]


def test_later_larger_products_do_not_replace_the_first_witness() -> None:
    """Retain the peak width independently for two occurrences of the same text."""
    neuron = EquationNeuron(
        {"v": "v + 1", "u": "90 * v - 90 * v"},
        state={"v": 2},
        method="map",
        threshold="v > v_prev",
        detection="crossing",
        substeps=3,
    )
    result = analyse_arithmetic(neuron, _Q, from_reset=True)
    left, right = result.witnessed_losses
    assert result.next_state["u"] == (0, 0)
    assert left.column == 0 and right.column == 9
    for site in (left, right):
        assert (site.substep, site.occurrences) == (1, 3)
        assert site.before == (180 * 256, 180 * 256)
        assert site.required_bits == 17 and site.peak_required_bits == 18
        assert "largest needs 18 signed bits" in site.describe()


def test_repeated_diagonal_correction_has_one_jacobian_site() -> None:
    """Each exponential Euler substep reuses the same source derivative."""
    model = EquationNeuron(
        {"v": "100 * v"},
        dt=2,
        method="exp_euler",
        threshold="v > v_prev",
        detection="crossing",
        substeps=8,
    )
    report = analyse_arithmetic(model, _Q, from_reset=True)
    (loss,) = report.witnessed_losses
    assert loss.location == "jacobian v" and loss.occurrences == 8
    assert report.next_state["v"] == (0, 0)


def test_threshold_arithmetic_can_change_the_event() -> None:
    """The wrapped decision word controls whether the reset is evaluated."""
    model = EquationNeuron({"v": "90"}, method="map", threshold="v * 2 > 0", reset={"v": "0"})
    result = analyse_arithmetic(model, _Q, from_reset=True)
    (decision,) = result.witnessed_losses
    assert decision.location == "threshold" and decision.stage == "decision"
    assert result.next_state["v"] == (23040, 23040)


def test_rounding_carry_and_left_shift_are_independent_loss_sites() -> None:
    """Expose an overflow before the shift even when the raw product still fits."""
    model = EquationNeuron({"x": "(x + 100) * (I + 100)"}, method="map", state={"x": 57.5})
    inputs = {"x": (57.5, 57.5), "I": (108.05078125, 108.05078125)}
    result = analyse_arithmetic(model, _Q, rounding="nearest", bounds=inputs)
    carry = result.witnessed_losses[0]
    assert carry.operation == "rounding increment"
    assert carry.before == (2**31, 2**31) and carry.after == (-(2**31), -(2**31))
    ratio = EquationNeuron({"v": "(I + I + I + I + I) / d"}, parameters={"d": 1}, method="map")
    shifted = analyse_arithmetic(ratio, QFormat(2, 2), bounds={"I": (1.75, 1.75)})
    assert [item.operation for item in shifted.losses] == ["dividend shift", "quotient"]
    assert shifted.next_state["v"] == (3, 3)


def test_unbound_history_and_unbounded_work_do_not_produce_a_proof() -> None:
    """One deterministic input word cannot establish the state of a delay or a draw."""
    random = EquationNeuron({"v": "rand()"}, method="map")
    delayed = EquationNeuron({"v": "I * 2"}, method="map")
    long = EquationNeuron({"v": "I"}, threshold="v > 0", detection="crossing", substeps=65537)
    for report in (
        analyse_arithmetic(random, _Q),
        analyse_arithmetic(delayed, _Q, pipelined=True, from_reset=True),
        analyse_arithmetic(long, _Q, from_reset=True),
    ):
        assert report.verdict == "unknown"
        assert not report.witness and report.next_state["v"] == (-32768, 32767)
        with pytest.raises(ValueError, match="unknown"):
            report.require_fit()
