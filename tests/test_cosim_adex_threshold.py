# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — AdEx threshold and adaptation traces

"""Compare AdEx event boundaries in the maintained Euler and Q16.16 profiles."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import pytest

from sc_neurocore.neurons.models.adex import AdExNeuron
from sc_neurocore.neurons.universal_dsl import UniversalNeuron
from tests.cosim_runtime import HAS_IVERILOG
from tools.host_limits import time_limit

_Q = 1 << 16
# From rest, the first drive places the fixed-point candidate at -50.25 mV.
# The second drives yield adjacent candidate voltages centred on -50 mV.
_FIRST = 1_933_185_400
_SECOND = (28_339_200, 28_341_200, 28_343_000)
_RELEASE = -500 * _Q


def _divide(value: int, divisor: int) -> int:
    """Divide a signed register by a positive integer toward zero."""
    return -(abs(value) // divisor) if value < 0 else value // divisor


def _candidates(v: int, w: int, current: int) -> tuple[int, int]:
    """Evaluate the two Euler candidates in the non-saturating test domain.

    Division truncates toward zero. Products use arithmetic right shifts.
    The exponential table samples the left edge of each 1/8-wide bin.
    """
    index = _divide(v + 55 * _Q, 2) >> 13
    exponential = round(math.exp(index / 8) * _Q)
    leak = _divide(-(v + 65 * _Q) + 2 * exponential, 20)
    drive = _divide(current - w, 200)
    adaptation = _divide(((v + 65 * _Q) >> 1) - w, 100)
    return v + (((leak + drive) * 6554) >> 16), w + ((adaptation * 6554) >> 16)


def test_float_boundary_and_quantization_shift() -> None:
    """Both float implementations agree, including where quantisation changes the event."""
    schema = UniversalNeuron.from_schema("adex")
    for offset, second in zip((-1, 0, 1), _SECOND, strict=True):
        schema.reset()
        neuron = AdExNeuron()
        for current in (_FIRST, second, _RELEASE):
            assert schema.step(I=current / _Q) == neuron.step(current / _Q) == 0
            assert schema.state == pytest.approx({"v": neuron.v, "w": neuron.w}, abs=1e-12)
            if current == second:
                candidate, _ = _candidates(*_candidates(-65 * _Q, 0, _FIRST), second)
                assert candidate == -50 * _Q + offset
                assert 0 < -50 - neuron.v < 0.001
    # Solve one Euler update from rest for a candidate exactly at threshold.
    schema.reset()
    neuron = AdExNeuron()
    equality_drive = (150 - 0.1 * math.exp(-5)) * 200
    assert -65 + 0.1 * (0.1 * math.exp(-5) + equality_drive / 200) == -50
    assert schema.step(I=equality_drive) == neuron.step(equality_drive) == 1
    assert (neuron.v, neuron.w) == (-68, 7)
    assert schema.state == {"v": -68, "w": 7}


@pytest.mark.skipif(not HAS_IVERILOG, reason="Icarus Verilog not available")
def test_emitted_and_shipped_threshold_trace(tmp_path: Path) -> None:
    """Check candidates, registered states, reset and event on each side of equality."""
    rtl = UniversalNeuron.from_schema("adex").to_verilog(
        module_name="sc_adex", data_width=32, fraction=16, function_lowering="lut-v1"
    )
    shipped = Path(__file__).resolve().parents[1] / "hdl/formal/catalogue/sc_adex.v"
    assert shipped.read_bytes() == (rtl.rstrip() + "\n").encode()
    lines = [
        "module tb; reg clk=0, rst_n=1; reg signed [31:0] drive=0;",
        "wire spike; wire signed [31:0] v,w;",
        "sc_adex dut(clk,rst_n,drive,spike,v,w); initial begin",
    ]
    expected: list[tuple[int, ...]] = []
    for offset, second in zip((-1, 0, 1), _SECOND, strict=True):
        lines.append('#1 rst_n=0; #1 $display("%0d %0d %0d",spike,v,w); #1 rst_n=1;')
        v, w = -65 * _Q, 0
        expected.append((0, v, w))
        for current in (_FIRST, second, _RELEASE):
            lines.append(
                f'drive={current}; #1 $write("%0d %0d ",dut.v_next,dut.w_next); '
                'clk=1; #1 $display("%0d %0d %0d",spike,v,w); clk=0;'
            )
            cv, cw = _candidates(v, w, current)
            if current == second:
                assert (cv, cw) == (-50 * _Q + offset, 483)
            event = int(cv >= -50 * _Q)
            v, w = (-68 * _Q, cw + 7 * _Q) if event else (cv, cw)
            expected.append((cv, cw, event, v, w))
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
