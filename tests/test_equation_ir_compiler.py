# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Public equation compiler source and domain contracts

"""Exercise native public equation compilation, source custody and domain refusals."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from sc_neurocore.compiler import compile_to_ir, compile_to_verilog, recompile_ir
from sc_neurocore.compiler.verilog_compiler import compile_to_datapath
from sc_neurocore.neurons.equation_builder import EquationNeuron
from tests.engine_requirement import require_engine

require_engine()

from sc_neurocore_engine.ir import parse_ir
from tools.host_limits import time_limit


def test_public_equation_reports_native_scalar_port_width_limit() -> None:
    """Wider internal words do not imply unsupported wider native input/state ports."""
    with pytest.raises(NotImplementedError, match="ports require data_width <= 64"):
        compile_to_ir(EquationNeuron({"v": "I"}, dt=1.0), data_width=72, fraction=0)


@pytest.mark.parametrize(
    ("signed", "overflow", "error"),
    [
        (False, "wrap", NotImplementedError),
        (True, "unknown", ValueError),
    ],
)
def test_public_equation_rejects_unsupported_state_commit_modes(
    signed: bool, overflow: str, error: type[Exception]
) -> None:
    """Invalid requested policies fail through the actual model compiler before emission."""
    with pytest.raises(error):
        compile_to_ir(EquationNeuron({"v": "I"}, dt=0.5), signed=signed, overflow=overflow)


def test_public_equation_rejects_reserved_native_module_identifier() -> None:
    """Native graph diagnostics propagate to the authored model's public request."""
    with pytest.raises(ValueError, match="invalid equation IR"):
        compile_to_ir(EquationNeuron({"v": "I"}, dt=0.5), module_name="SYNTHESIS")


def test_native_equation_source_uses_initial_state_and_preserves_live_state() -> None:
    """Model identity and graph stay constant after live state and RNG counters advance."""
    neuron = EquationNeuron(
        {"v": "rand() + gain * I", "w": "v - w"},
        state={"v": 0.25, "w": -0.5},
        parameters={"gain": 0.5},
        threshold="v > 1",
        reset={"w": "v", "v": "0"},
        dt=0.5,
        rng_seed=(1 << 63) + 7,
        random_stream=(1 << 31) + 9,
    )
    first = compile_to_ir(neuron)
    neuron.step(0.75)
    live = dict(neuron.state)
    second = compile_to_ir(neuron)
    assert neuron.state == live
    assert first.graph.to_text() == second.graph.to_text()
    payload = first.graph.source_payload
    assert payload is not None
    source = json.loads(payload)
    assert source["schema"] == "sc-equation-source.v1"
    assert source["model"]["initial_state"] == [["v", 0.25], ["w", -0.5]]
    assert source["model"]["reset"] == [["w", "v"], ["v", "0"]]
    assert source["model"]["rng_seed"] == (1 << 63) + 7
    assert source["model"]["random_stream"] == (1 << 31) + 9
    assert source["numeric"]["function_lowering"] == "lut-v1"
    assert first.graph.source_sha256 == hashlib.sha256(payload.encode()).hexdigest()
    restored = parse_ir(first.graph.to_text())
    assert restored.source_payload == payload
    assert restored.emit_sv() == first.graph.emit_sv()
    assert restored.emit_mlir() == first.graph.emit_mlir()


@pytest.mark.parametrize(
    "expression",
    [
        "I / v",
        "I / tau",
        "I / v if v >= 0 else 0",
        "I / v if v < 1 else 0",
        "I / v if v <= 0 or I / v > 0 else 0",
        "I / v if v > I else 0",
        "I / v if v > -I else 0",
        "I / v if v > 1j else 0",
        "I / (v + 0.5) if -2 < v and v < -3 else 0",
        "I / (v + 0.5) if v == -0.5 else 0",
        "I / (v + 0.5) if v else 0",
    ],
)
def test_native_equation_refuses_unproven_zero_divisors(expression: str) -> None:
    """Quantized-zero constants and branches containing zero refuse before graph emission."""
    neuron = EquationNeuron({"v": expression}, parameters={"tau": 0.0001}, method="map")
    with pytest.raises(ValueError, match="may encode zero"):
        compile_to_ir(neuron)


@pytest.mark.parametrize(
    ("expression", "ranges", "fixed_divisor", "positive"),
    [
        ("I / v if v > 0 else 0", ((1, 32767),), None, False),
        ("I / v if v < 0 else 0", ((-32768, -1),), None, False),
        ("0 if v >= 0 else I / v", ((-32768, -1),), None, False),
        ("I / v if v < 0 or v > 0 else 0", ((-32768, -1), (1, 32767)), None, False),
        ("I / v if 0 < v else 0", ((1, 32767),), None, False),
        ("I / v if 0 < v < 2 else 0", ((1, 511),), None, False),
        ("I / v if v > 0 and I / v > 0 else 0", ((1, 32767),), None, True),
        ("I / tau", ((-32768, 32767),), 768, False),
        ("I / -3", ((-32768, 32767),), -768, False),
    ],
)
def test_native_equation_preserves_admitted_quotients_and_source_guards(
    expression: str,
    ranges: tuple[tuple[int, int], ...],
    fixed_divisor: int | None,
    positive: bool,
    tmp_path: Path,
) -> None:
    """Actual zero/negative/positive fabric traces match independent signed quotient words."""
    neuron = EquationNeuron({"v": "I", "w": expression}, parameters={"tau": 3.0}, method="map")
    result = compile_to_ir(neuron, "division_subject", 16, 8, overflow="wrap")
    sv = result.graph.emit_sv()
    assert " / " in sv
    top, tb, exe = tmp_path / "top.sv", tmp_path / "tb.sv", tmp_path / "sim.vvp"
    top.write_text(sv)
    bench = "module tb;reg clk=0,rst_n=1;reg signed [15:0] I_t=0;wire signed [15:0] v,w;wire spike;division_subject dut(.clk(clk),.rst_n(rst_n),.I_t(I_t),.v_out(v),.w_out(w),.spike_out(spike));initial begin #1;rst_n=0;#1;rst_n=1;"
    previous = 0
    for value in [0, 384, -768, 512, 256, 0, 256]:
        allowed = any(low <= previous <= high for low, high in ranges)
        divisor = previous if fixed_divisor is None else fixed_divisor
        expected = (
            0
            if not allowed
            else (abs(value << 8) // abs(divisor)) * (-1 if (value < 0) != (divisor < 0) else 1)
        )
        if positive and expected <= 0:
            expected = 0
        bench += f"I_t=16'h{value & 65535:x};#2;clk=1;#1;if(w !== 16'h{expected & 65535:x}) $fatal(1,\"quotient mismatch\");clk=0;#1;"
        previous = value
    tb.write_text(bench + '$display("OBS guarded");$finish;end endmodule')
    subprocess.run(
        ["iverilog", "-g2012", "-s", "tb", "-o", str(exe), str(top), str(tb)],
        capture_output=True,
        text=True,
        check=True,
        timeout=time_limit(60),
    )
    observed = subprocess.run(
        ["vvp", str(exe)], capture_output=True, text=True, check=True, timeout=time_limit(60)
    )
    assert "OBS guarded" in observed.stdout


@pytest.mark.parametrize("mode", ("lut-v1", "v2"))
@pytest.mark.parametrize(("width", "fraction"), ((16, 8), (32, 12), (64, 32)))
def test_equation_headers_preserve_numeric_identity(mode: str, width: int, fraction: int) -> None:
    """Even a linear equation with no function units must identify the requested mode."""
    model = EquationNeuron({"v": "I - v"}, dt=0.5)
    direct = compile_to_verilog(model, "linear", width, fraction, function_lowering=mode)
    folded = compile_to_datapath(model, "linear", width, fraction, function_lowering=mode)
    graph = compile_to_ir(model, "linear", width, fraction, function_lowering=mode).graph
    restored = recompile_ir(graph.to_text()).graph
    label = f"// Fixed-point: Q{width - fraction}.{fraction} ({width}-bit signed), function_lowering={mode}"
    for text in (direct, folded, graph.emit_sv(), restored.emit_sv(), restored.emit_mlir()):
        assert text.splitlines().count(label) == 1
        assert text.index(label) < text.index("module ")


def test_shared_program_constants_preserve_legacy_replay() -> None:
    """Replay both graph layouts without confusing function operands or graph IDs."""
    from sc_neurocore.compiler.native_equation.replay import restore_source

    neuron = EquationNeuron({"v": "exp(v) + exp(I)"}, method="map")
    graph = compile_to_ir(neuron, function_lowering="v2", bit_select_tables=False).graph
    text = graph.to_text()
    words = [
        line.split(" = ")[1]
        for line in text.splitlines()
        if " = sc.constant " in line and line.endswith(" : i64")
    ]
    assert words and len(words) == len(set(words))
    assert graph.source_payload is not None
    assert json.loads(graph.source_payload)["program_constants"] == "shared"
    legacy = compile_to_ir(neuron, function_lowering="v2", share_program_constants=False).graph
    assert legacy.source_payload is not None
    assert "program_constants" not in json.loads(legacy.source_payload)
    assert len(legacy) - len(graph) == len(words)
    for original in (legacy, graph):
        payload = original.source_payload
        assert payload is not None
        model, q, name, stages, points = restore_source(payload)
        assert model.equations == neuron.equations and q.function_lowering == "v2"
        assert (name, stages, points) == ("sc_equation_neuron", 0, [])
        restored = recompile_ir(original.to_text()).graph
        assert restored.to_text() == original.to_text()
        assert restored.emit_sv() == original.emit_sv()
        assert restored.emit_mlir() == original.emit_mlir()


@pytest.mark.parametrize("expression", ["exp(v) - exp(I)", "sqrt(v) + sqrt(I)", "rand() - rand()"])
def test_shared_program_fabric_matches_direct_rtl(expression: str, tmp_path: Path) -> None:
    """Keep independently driven operands, coefficient lookups and random sites distinct."""
    from tests.test_native_equation_division import _word_trace

    model = EquationNeuron({"v": expression}, state={"v": 0.75}, method="map", rng_seed=123)
    name = "sharing_subject"
    compiled = compile_to_ir(model, name, function_lowering="v2")
    source = compiled.graph.source_payload
    assert source is not None and json.loads(source)["program_constants"] == "shared"
    hardware = recompile_ir(compiled.graph.to_text()).graph.emit_sv()
    direct = compile_to_verilog(model, name, function_lowering="v2")
    expected = _word_trace(direct, model, name, 0.125, 5, 16, 8, tmp_path)
    actual = _word_trace(hardware, model, name, 0.125, 5, 16, 8, tmp_path)
    assert len(actual) == 5 and actual == expected
    assert len({int(row[1]) for row in actual}) > 1


def test_program_sharing_requires_explicit_boolean_and_exact_graph() -> None:
    """Reject implicit modes and a correctly rehashed source bound to the wrong layout."""
    from tests.test_native_equation_source import _payload

    model = EquationNeuron({"v": "sqrt(v) + sqrt(I)"}, method="map")
    with pytest.raises(TypeError, match="share_program_constants"):
        compile_to_ir(model, share_program_constants=json.loads("1"))
    graph = compile_to_ir(model, function_lowering="v2").graph
    source = graph.source_payload
    assert source is not None
    data = json.loads(source)
    assert data.pop("program_constants") == "shared"
    legacy = json.dumps(data, sort_keys=True, separators=(",", ":"))
    with pytest.raises(ValueError, match="does not match native graph"):
        recompile_ir(_payload(graph.to_text(), legacy))
    with pytest.raises(ValueError, match="noncanonical"):
        recompile_ir(_payload(graph.to_text(), source.replace('"shared"', '"invalid"')))


def test_table_layout_is_bound_to_exact_replay() -> None:
    """Preserve both earlier layouts and reject a forged table selector."""
    from tests.test_native_equation_source import _payload

    neuron = EquationNeuron({"v": "exp(v) + exp(I)"}, method="map")
    current = compile_to_ir(neuron, function_lowering="v2").graph
    source = current.source_payload
    assert source is not None
    assert json.loads(source)["table_selection"] == "index_bits"
    previous = compile_to_ir(neuron, function_lowering="v2", bit_select_tables=False).graph
    legacy = compile_to_ir(neuron, function_lowering="v2", share_program_constants=False).graph
    independent = compile_to_ir(
        neuron, function_lowering="v2", share_program_constants=False, bit_select_tables=True
    ).graph
    assert independent.source_payload is not None
    metadata = json.loads(independent.source_payload)
    assert metadata["table_selection"] == "index_bits" and "program_constants" not in metadata
    for optimized in (current, independent):
        assert recompile_ir(optimized.to_text()).graph.to_text() == optimized.to_text()
    assert len(current) < len(previous) < len(legacy)
    for graph in (previous, legacy):
        old = graph.source_payload
        assert old is not None and "table_selection" not in json.loads(old)
        assert recompile_ir(graph.to_text()).graph.to_text() == graph.to_text()
        with pytest.raises(ValueError, match="does not match native graph"):
            recompile_ir(_payload(current.to_text(), old))
    with pytest.raises(ValueError, match="noncanonical"):
        recompile_ir(_payload(current.to_text(), source.replace('"index_bits"', '"unknown"')))
    with pytest.raises(TypeError, match="bit_select_tables"):
        compile_to_ir(neuron, bit_select_tables=json.loads("1"))
