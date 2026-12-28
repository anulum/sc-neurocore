# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Medvedev map Python-to-Verilog co-simulation

"""Bounded 32-bit fixed-point evidence for the Medvedev first-return map."""

from __future__ import annotations

import math
import re
import subprocess
import tempfile
from pathlib import Path

import pytest

from sc_neurocore.compiler.equation_compiler import Q88
from sc_neurocore.neurons.models.medvedev_map import MedvedevMapNeuron
from sc_neurocore.neurons.universal_dsl import UniversalNeuron
from tests.cosim_support import HAS_IVERILOG
from tools.host_limits import time_limit

SCHEMA_DIRECTORY = Path(__file__).resolve().parents[1] / "src/sc_neurocore/neurons/model_schemas"
TraceRow = tuple[int, float]


def _signed_literal(value: int) -> str:
    """Render one signed 32-bit testbench literal."""
    if value < 0:
        return f"-32'sd{abs(value)}"
    return f"32'sd{value}"


def _rtl_trace(n_steps: int, current: float, *, fraction: int, lowering: str) -> list[TraceRow]:
    """Compile and execute the generated RTL trace with the requested binary point."""
    assert HAS_IVERILOG, "iverilog is required for Medvedev co-simulation"
    neuron = UniversalNeuron.from_schema("medvedev_map")
    module_name = "sc_medvedev_map_trace"
    verilog = neuron.to_verilog(
        module_name=module_name, data_width=32, fraction=fraction, function_lowering=lowering
    )
    current_q = Q88(data_width=32, fraction=fraction).encode(current)
    testbench = "\n".join(
        [
            "`timescale 1ns / 1ps",
            "module tb_sc_medvedev_map_trace;",
            "reg clk = 1'b0;",
            "reg rst_n = 1'b0;",
            "wire spike_out;",
            "wire signed [31:0] u_out;",
            "always #5 clk = ~clk;",
            f"{module_name} uut (",
            "    .clk(clk), .rst_n(rst_n),",
            f"    .I_t({_signed_literal(current_q)}),",
            "    .spike_out(spike_out), .u_out(u_out)",
            ");",
            "integer step_index;",
            "initial begin",
            "    #23; rst_n = 1'b1;",
            (
                f"    for (step_index = 0; step_index < {n_steps}; "
                "step_index = step_index + 1) begin"
            ),
            "        @(posedge clk); #1;",
            '        $display("MEDVEDEV_TRACE %0d %0d", spike_out, u_out);',
            "    end",
            "    $finish;",
            "end",
            "endmodule",
        ]
    )

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        rtl_path = root / f"{module_name}.v"
        testbench_path = root / f"tb_{module_name}.v"
        executable = root / f"tb_{module_name}"
        rtl_path.write_text(verilog, encoding="utf-8")
        testbench_path.write_text(testbench, encoding="utf-8")
        subprocess.run(
            ["iverilog", "-g2012", "-o", str(executable), str(rtl_path), str(testbench_path)],
            capture_output=True,
            text=True,
            timeout=time_limit(30),
            check=True,
        )
        simulation = subprocess.run(
            ["vvp", str(executable)],
            capture_output=True,
            text=True,
            timeout=time_limit(30),
            check=True,
        )

    rows = re.findall(r"^MEDVEDEV_TRACE (-?\d+) (-?\d+)$", simulation.stdout, re.MULTILINE)
    scale = float(1 << fraction)
    trace = [(int(event), int(u_q) / scale) for event, u_q in rows]
    assert len(trace) == n_steps, (
        f"Medvedev RTL emitted {len(trace)} rows; expected {n_steps}:\n{simulation.stdout}"
    )
    return trace


def _hand_schema_trace(current: float, n_steps: int) -> list[TraceRow]:
    """Return exact hand/TOML/JSON evidence for the calibrated recurrence."""
    hand = MedvedevMapNeuron()
    toml_schema = UniversalNeuron.from_schema(SCHEMA_DIRECTORY / "medvedev_map.toml")
    json_schema = UniversalNeuron.from_schema(SCHEMA_DIRECTORY / "medvedev_map.json")
    trace: list[TraceRow] = []
    for _step in range(n_steps):
        hand_event = hand.step(current)
        toml_event = int(bool(toml_schema.step(I=current)))
        json_event = int(bool(json_schema.step(I=current)))
        assert toml_event == json_event == hand_event
        assert toml_schema.state == json_schema.state == {"u": hand.u}
        trace.append((hand_event, hand.u))
    return trace


def test_hand_toml_and_json_are_exact_at_enrolled_operating_point() -> None:
    """Both authored schemas must equal the hand recurrence exactly."""
    trace = _hand_schema_trace(current=2.0, n_steps=100)
    assert sum(row[0] for row in trace) == 75


def test_q1616_event_vector_and_state_envelope() -> None:
    """Q16.16 must retain all events and the bounded slow-calcium orbit."""
    hand_trace = _hand_schema_trace(current=2.0, n_steps=100)
    rtl_trace = _rtl_trace(n_steps=100, current=2.0, fraction=16, lowering="lut-v1")
    assert [row[0] for row in rtl_trace] == [row[0] for row in hand_trace]
    assert sum(row[0] for row in rtl_trace) == 75
    state_error = max(
        abs(expected[1] - observed[1])
        for expected, observed in zip(hand_trace, rtl_trace, strict=True)
    )
    assert state_error < 0.007813


@pytest.mark.parametrize(("lowering", "limit"), [("lut-v1", 0.01034), ("v2", 0.000013)])
def test_q1319_preserves_unit_drive_events(lowering: str, limit: float) -> None:
    """Keep the full event vector and bound calcium error at the unit drive."""
    hand = MedvedevMapNeuron()
    toml = UniversalNeuron.from_schema(SCHEMA_DIRECTORY / "medvedev_map.toml")
    paired = UniversalNeuron.from_schema(SCHEMA_DIRECTORY / "medvedev_map.json")
    rtl = _rtl_trace(n_steps=64, current=1.0, fraction=19, lowering=lowering)
    for event, calcium in rtl:
        assert hand.step(1.0) == toml.step(I=1.0) == paired.step(I=1.0) == event == 1
        assert toml.state == paired.state
        target = float(toml.state["u"])
        # The hand model uses math.exp/log and the schema uses NumPy.
        assert abs(hand.u - target) <= math.ulp(target)
        assert abs(calcium - target) < limit
        assert abs(calcium - hand.u) < limit


def test_calibrated_d_requires_thirteen_signed_integer_bits() -> None:
    """The disclosed Eq. 4.13 scale needs at least thirteen bits including the sign."""
    d = MedvedevMapNeuron().d
    q88 = Q88(data_width=16, fraction=8)
    q1616 = Q88(data_width=32, fraction=16)
    assert Q88(data_width=32, fraction=20).max_value < d
    assert Q88(data_width=32, fraction=19).check_range(d, label="d") == []
    assert d > q88.max_value
    assert d < q1616.max_value
    assert q88.check_range(d, label="d")
    assert q1616.check_range(d, label="d") == []
