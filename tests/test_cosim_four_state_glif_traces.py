# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Four-state GLIF RK4 trace verification

"""Compare every registered state and candidate of the maintained Q16.16 GLIF."""

from __future__ import annotations

import random
import shutil
import subprocess
from pathlib import Path

import pytest

from sc_neurocore.compiler.hardware_numeric_contract import hardware_numeric_contract
from sc_neurocore.compiler.q_format import QFormat
from sc_neurocore.neurons.models.sc_four_state_glif import SCFourStateGLIFNeuron
from sc_neurocore.neurons.universal_dsl import UniversalNeuron
from tests.bit_true_drive_support import kernel_words
from tests.cosim_runtime import HAS_IVERILOG
from tools.host_limits import time_limit

_Q = 1 << 16
_LO = -(1 << 31)
_HI = (1 << 31) - 1
_REST = (-70 * _Q, -50 * _Q, 0, 0)
_State = tuple[int, ...]


def _divide(value: int, divisor: int) -> int:
    """Divide toward zero, as signed Verilog division does."""
    return -(-value // divisor) if value < 0 else value // divisor


def _clip(word: int) -> int:
    """Clamp a widened candidate or post-event sum to signed Q16.16."""
    return max(_LO, min(_HI, word))


def _slope(state: _State, drive: int) -> _State:
    """Apply the four derivatives with full-width sums and a Q16.16 gain."""
    v, theta, fast, slow = state
    displacement = v + 70 * _Q
    return (
        _divide(drive + fast + slow - displacement, 10),
        _divide(-50 * _Q - theta + ((655 * displacement) >> 16), 100),
        _divide(-fast, 10),
        _divide(-slow, 200),
    )


def _candidate(state: _State, drive: int) -> _State:
    """Round each RK stage at its register boundary, then saturate the final sum."""
    stages = [_slope(state, drive)]
    for shift in (1, 1, 0):
        intermediate = tuple(
            ((base + (slope >> shift) - _LO) % (1 << 32)) + _LO
            for base, slope in zip(state, stages[-1], strict=True)
        )
        stages.append(_slope(intermediate, drive))
    return tuple(
        _clip(base + (((a + 2 * b + 2 * c + d) * 10923) >> 16))
        for base, a, b, c, d in zip(state, *stages, strict=True)
    )


def _sequences() -> list[list[int]]:
    """Include one-LSB crossings, negative saturation, repeated spikes and mixed input."""
    rng = random.Random(383)
    return [
        [13_773_760, -_Q],
        [13_773_770, -_Q],
        [13_773_780, -_Q],
        [_LO] * 65,
        [_HI] * 3,
        [rng.randrange(-10 * _Q, 135 * _Q) for _ in range(128)],
    ]


def _trace(sequence: list[int], fast: int, slow: int) -> list[_State]:
    """Return candidates, event and committed words from one reset."""
    state: _State = _REST
    rows = []
    for drive in sequence:
        candidate = _candidate(state, drive)
        v, theta, a, b = candidate
        event = int(v >= theta)
        state = (
            (-70 * _Q, _clip(theta + 2 * _Q), _clip(a + fast), _clip(b + slow))
            if event
            else candidate
        )
        rows.append((*candidate, event, *state))
    return rows


def test_numeric_contract_refuses_wrapped_slow_decay() -> None:
    """Only the wider profile represents the positive slow time constant."""
    model = UniversalNeuron.from_schema("sc_four_state_glif").to_equation_neuron()
    narrow = hardware_numeric_contract(model, QFormat.from_string("Q8.8"))
    assert not narrow.representable
    (problem,) = narrow.blocking
    assert (problem.name, problem.value, problem.rtl_value) == ("tau_asc2", 200, -56)
    assert "tau_asc2" in narrow.refusal()
    assert hardware_numeric_contract(model, QFormat.from_string("Q16.16")).representable


@pytest.mark.skipif(
    not shutil.which("gcc") or not shutil.which("rustc"), reason="Requires GCC and Rust"
)
@pytest.mark.parametrize("stress", [False, True], ids=["defaults", "reset-overflow"])
def test_generated_kernels_match_the_four_registers(tmp_path: Path, stress: bool) -> None:
    """Replay the same signed words twice across reset in compiled C and Rust."""
    model = UniversalNeuron.from_schema("sc_four_state_glif").to_equation_neuron()
    fast, slow = (_HI, _LO) if stress else (_Q, _Q // 2)
    if stress:
        model.parameters.update(r_asc1=fast / _Q, r_asc2=slow / _Q)
    for sequence in [[_HI, _HI, 0]] if stress else _sequences():
        expected = [list(row[4:]) for row in _trace(sequence, fast, slow)]
        assert kernel_words(model, sequence, 32, 16, "lut-v1", tmp_path) == expected


def test_four_state_reference_at_quantized_crossing() -> None:
    """Separate the float RK4 reference from a quantisation-induced early event."""
    schema = UniversalNeuron.from_schema("sc_four_state_glif")
    for offset, sequence in zip((-1, 0, 1), _sequences()[:3], strict=True):
        schema.reset()
        hand = SCFourStateGLIFNeuron()
        current = sequence[0] / _Q
        assert schema.step(I=current) == hand.step(current) == 0
        assert 0 < hand.theta - hand.v < 0.001
        assert schema.state == pytest.approx(
            {"v": hand.v, "theta": hand.theta, "i_asc1": hand.i_asc1, "i_asc2": hand.i_asc2},
            abs=1e-12,
        )
        v, theta, _, _ = _candidate(_REST, sequence[0])
        assert v - theta == offset


@pytest.mark.skipif(not HAS_IVERILOG, reason="Icarus Verilog not available")
@pytest.mark.parametrize("stress", [False, True], ids=["defaults", "reset-overflow"])
def test_four_state_rk4_registers(tmp_path: Path, stress: bool) -> None:
    """Check all candidates and outputs before and after every clock and reset."""
    rtl = UniversalNeuron.from_schema("sc_four_state_glif").to_verilog(
        module_name="sc_four_state_glif", data_width=32, fraction=16, function_lowering="lut-v1"
    )
    shipped = Path(__file__).resolve().parents[1] / "hdl/formal/catalogue/sc_four_state_glif.v"
    assert shipped.read_bytes() == (rtl.rstrip() + "\n").encode()
    fast, slow = (_HI, _LO) if stress else (_Q, _Q // 2)
    overrides = f"#(.P_R_ASC1({fast}), .P_R_ASC2({slow}))" if stress else ""
    lines = [
        "module tb; reg clk=0, rst_n=1; reg signed [31:0] drive=0;",
        "wire spike; wire signed [31:0] v,theta,a,b;",
        f"sc_four_state_glif {overrides} dut(clk,rst_n,drive,spike,v,theta,a,b); initial begin",
    ]
    expected: list[tuple[int, ...]] = []
    for sequence in [[_HI, _HI, 0]] if stress else _sequences():
        lines.append(
            '#1 rst_n=0; #1 $display("%0d %0d %0d %0d %0d",spike,v,theta,a,b); #1 rst_n=1;'
        )
        expected.append((0, *_REST))
        for drive in sequence:
            lines.append(
                f'drive={drive}; #1 $write("%0d %0d %0d %0d ", dut.v_next,dut.theta_next,'
                "dut.i_asc1_next,dut.i_asc2_next); clk=1; "
                '#1 $display("%0d %0d %0d %0d %0d",spike,v,theta,a,b); clk=0;'
            )
        expected.extend(_trace(sequence, fast, slow))
    if stress:
        assert expected[2][4] == 1
        assert expected[2][2] > 0 and expected[2][3] < 0
        assert expected[2][-2:] == (_HI, _LO)
    else:
        assert any(row[-4] == _LO for row in expected)
    lines.append("end endmodule")
    (tmp_path / "tb.v").write_text("\n".join(lines), encoding="utf-8")
    subprocess.run(
        ["iverilog", "-g2012", "-s", "tb", "-o", "sim", str(shipped), "tb.v"],
        cwd=tmp_path,
        check=True,
        timeout=time_limit(30),
    )
    trace = subprocess.check_output(["vvp", "sim"], cwd=tmp_path, text=True, timeout=time_limit(30))
    assert [tuple(map(int, line.split())) for line in trace.splitlines()] == expected
