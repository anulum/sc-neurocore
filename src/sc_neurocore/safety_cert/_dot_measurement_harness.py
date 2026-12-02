# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Instrument trigger and common serial score interface

"""Build a common synchronous transaction wrapper for the two dot-product cores."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sc_neurocore.safety_cert._dot_measurement_testbench import measurement_testbench
from sc_neurocore.safety_cert._stochastic_seed_model import Q88_SCALE
from sc_neurocore.safety_cert.dense_cosim import CosimError, SimulatorUnavailableError
from sc_neurocore.studio.bit_true_execution import (
    NativeExecutionError,
    native_tool_version,
    run_native_command,
)
from sc_neurocore.studio.resource_feedback import with_instanced_primitives

if TYPE_CHECKING:
    from sc_neurocore.safety_cert._stochastic_sweep_trial import DotProductWorkload

_OPERAND_BITS = Q88_SCALE.bit_length()
_TOP = "sc_dot_measurement"


def _wrap(
    name: str,
    operand_count: int,
    score_count: int,
    score_bits: int,
    frame_word_bits: int,
    latency: int,
) -> str:
    """Connect the native core to full-frame loading, capture and serial readout."""
    input_bits = operand_count * _OPERAND_BITS
    output_bits = score_count * frame_word_bits
    core_connections = [".clk(clk)", ".rst_n(core_rst_n)"]
    core_connections.extend(
        f".operand_{i}(operands[{i * _OPERAND_BITS} +: {_OPERAND_BITS}])"
        for i in range(operand_count)
    )
    core_connections.extend(f".score_{i}(scores[{i}])" for i in range(score_count))
    connections = ",\n        ".join(core_connections)
    scores = ", ".join(
        f"{{{frame_word_bits - score_bits}'d0, scores[{i}]}}"
        if frame_word_bits != score_bits
        else f"scores[{i}]"
        for i in reversed(range(score_count))
    )
    counter_width, load_width = latency.bit_length(), input_bits.bit_length()
    return f"""
module {_TOP} (
    input wire clk, rst_n, load, serial_in, start, read,
    output wire serial_out,
    output reg busy, done
);
    reg [{input_bits - 1}:0] operands;
    reg [{output_bits - 1}:0] result_bits;
    reg [{load_width - 1}:0] loaded;
    reg [{counter_width - 1}:0] remaining;
    wire core_rst_n = rst_n && busy;
    wire [{score_bits - 1}:0] scores [0:{score_count - 1}];
    assign serial_out = result_bits[{output_bits - 1}];

    {name} core (
        {connections}
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            operands <= 0;
            result_bits <= 0;
            loaded <= 0;
            remaining <= 0;
            busy <= 0;
            done <= 0;
        end else begin
            done <= 0;
            if (busy) begin
                if (remaining == 0) begin
                    result_bits <= {{{scores}}};
                    busy <= 0;
                    done <= 1;
                end else begin
                    remaining <= remaining - 1'b1;
                end
            end else if (start && loaded == {load_width}'d{input_bits}) begin
                remaining <= {counter_width}'d{latency};
                loaded <= 0;
                busy <= 1;
            end else begin
                if (load && loaded < {load_width}'d{input_bits}) begin
                    operands <= {{operands[{input_bits - 2}:0], serial_in}};
                    loaded <= loaded + 1'b1;
                end
                if (read) result_bits <= result_bits << 1;
            end
        end
    end
endmodule
"""


def _verify(rtl: str, testbench: str, count: int, timeout: float) -> dict[str, str]:
    """Run Icarus on the wrapper and require every framed transaction to complete."""
    iverilog, vvp = shutil.which("iverilog"), shutil.which("vvp")
    if iverilog is None or vvp is None:
        raise SimulatorUnavailableError(
            "Icarus Verilog is required to qualify the measurement harness"
        )
    with tempfile.TemporaryDirectory(prefix="scn-dot-measurement-") as directory:
        work = Path(directory)
        design, bench, binary = (work / name for name in ("design.sv", "bench.sv", "sim.vvp"))
        design.write_text(rtl, encoding="utf-8")
        bench.write_text(testbench, encoding="utf-8")
        try:
            run_native_command(
                [
                    iverilog,
                    "-g2012",
                    "-s",
                    "measurement_tb",
                    "-o",
                    str(binary),
                    str(design),
                    str(bench),
                ],
                timeout_seconds=timeout,
            )
            result = run_native_command([vvp, "-n", str(binary)], timeout_seconds=timeout)
        except NativeExecutionError as error:
            raise CosimError(f"measurement harness co-simulation failed: {error}") from error
    if f"SCN_MEASUREMENT_COMPLETE {count}" not in result.stdout.splitlines():
        raise CosimError("measurement harness did not complete every transaction")
    return {
        "iverilog": native_tool_version(iverilog, "iverilog"),
        "vvp": native_tool_version(vvp, "vvp"),
    }


def qualify_measurement_harness(
    workload: DotProductWorkload,
    binary: dict[str, Any],
    points: Sequence[dict[str, Any]],
    timeout_seconds: float,
) -> dict[str, Any]:
    """Emit and verify the common serial interface for the binary and stochastic scores."""
    weights = tuple(word for row in workload.weights for word in row)
    cases = tuple(vector + weights for vector in workload.inputs)
    score_count = len(workload.weights)
    frame_word_bits: int = binary["score_bits"]

    def qualify(name: str, core: dict[str, Any], score_bits: int, latency: int) -> dict[str, Any]:
        """Bind the emitted wrapper, core and checked transaction geometry."""
        score_values: Sequence[Sequence[int]] = core["scores"]
        testbench = measurement_testbench(
            cases, score_values, _OPERAND_BITS, frame_word_bits, latency + 1
        )
        rtl = with_instanced_primitives(core["rtl"]) + _wrap(
            name, len(cases[0]), score_count, score_bits, frame_word_bits, latency
        )
        simulator = _verify(rtl, testbench, len(cases), timeout_seconds)
        return {
            "rtl": rtl,
            "rtl_sha256": sha256(rtl.encode()).hexdigest(),
            "core_rtl_sha256": core["rtl_sha256"],
            "testbench": testbench,
            "busy_cycles": latency + 1,
            "verified_transactions": len(cases),
            "simulator": simulator,
        }

    return {
        "top": _TOP,
        "evidence": "RTL co-simulation",
        "operand_word_bits": _OPERAND_BITS,
        "operand_count": len(cases[0]),
        "result_word_bits": frame_word_bits,
        "result_count": score_count,
        "bit_order": "lane zero in the least-significant bits; transfer most-significant bit first",
        "trigger": "busy from accepted start until score capture; done pulses on capture",
        "binary": qualify(
            "binary_dot", binary, frame_word_bits, binary["post_reset_latency_cycles"]
        ),
        "stochastic": [
            {
                "length": point["length"],
                "seed_policy": point["seed_policy"],
                **qualify(
                    "stochastic_scores",
                    point["representative_route"]["score_interface"],
                    (len(workload.inputs[0]) * point["length"]).bit_length(),
                    point["post_reset_latency_cycles"],
                ),
            }
            for point in points
        ],
    }
