# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio native and direct SystemVerilog emission HTTP contracts

"""Native IR emission and direct Python equation emission retain distinct contracts."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from starlette.testclient import TestClient

from sc_neurocore.neurons.equation_builder import from_equations
from sc_neurocore.studio.equation_ir import EquationIRRefusal, build_equation_ir
from sc_neurocore.studio.equation_ir_schema import EquationIRRequest
from tests.bit_true_cosim_support import _rows, _testbench
from tests.test_native_equation_division import _word_trace
from tests.studio_compiler_support import LIF_EQ, LIF_IR_REQUEST, client as client
from tools.host_limits import time_limit


class TestSVEmit:
    """Exercise both maintained SystemVerilog delivery paths through HTTP."""

    def test_emit_sv_from_ir(self, client: TestClient) -> None:
        """Replay bound source before emitting its native SystemVerilog."""
        build = client.post("/api/ir/build", json=LIF_IR_REQUEST).json()
        r = client.post("/api/ir/emit-sv", json={"ir_text": build["ir_text"]})
        assert r.status_code == 200
        data = r.json()
        assert "systemverilog" in data
        assert "module" in data["systemverilog"]
        assert len(data["systemverilog"]) > 50
        assert data["source_replay"] == "passed"

    def test_emit_sv_direct(self, client: TestClient) -> None:
        """Preserve the separate direct Python equation-to-Verilog contract."""
        request = {k: v for k, v in LIF_EQ.items() if k not in {"dt", "duration", "current"}}
        r = client.post("/api/ir/emit-sv-direct", json=request)
        assert r.status_code == 200
        data = r.json()
        assert "verilog" in data
        assert "module" in data["verilog"]
        assert data["module_name"] == "sc_ode_neuron"


@pytest.mark.skipif(
    shutil.which("iverilog") is None or shutil.which("vvp") is None,
    reason="Icarus Verilog is required to execute the public exports",
)
@pytest.mark.parametrize("native", [False, True], ids=["direct", "native-ir"])
def test_studio_rtl_exports_execute_signed_minimum(
    client: TestClient, tmp_path: Path, native: bool
) -> None:
    """Both public exports must integrate the emitted negative word with the correct sign."""
    if native:
        built = client.post(
            "/api/ir/build",
            json={
                "schema_version": "studio.equation-ir-request.v1",
                "model": {
                    "equations": [{"name": "v", "expression": "-(128.0)"}],
                    "initial_state": [{"name": "v", "value": 0.0}],
                    "dt": {"value": 0.1},
                },
                "profile": {"module_name": "signed_minimum"},
            },
        )
        assert built.status_code == 200, built.text
        emitted = client.post("/api/ir/emit-sv", json={"ir_text": built.json()["ir_text"]})
        assert emitted.status_code == 200, emitted.text
        assert emitted.json()["source_replay"] == "passed"
        source = emitted.json()["systemverilog"]
    else:
        emitted = client.post(
            "/api/ir/emit-sv-direct",
            json={
                "equations": ["dv/dt = -(128.0)"],
                "init": {"v": 0.0},
                "module_name": "signed_minimum",
            },
        )
        assert emitted.status_code == 200, emitted.text
        source = emitted.json()["verilog"]
    model = from_equations("dv/dt = -(128.0)", init={"v": 0.0}, dt=0.1)
    (tmp_path / "dut.sv").write_text(source, encoding="utf-8")
    bench = _testbench(model, "signed_minimum", 0.0, 4, 16, 8)
    (tmp_path / "tb.sv").write_text(bench, encoding="utf-8")
    subprocess.run(
        ["iverilog", "-g2012", "-o", "run.vvp", "dut.sv", "tb.sv"],
        cwd=tmp_path,
        capture_output=True,
        check=True,
        timeout=time_limit(120),
    )
    run = subprocess.run(
        ["vvp", "run.vvp"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=time_limit(120),
    )
    step = (-32768 * 26) >> 8
    assert _rows(run.stdout) == [["0", str(step * index)] for index in range(1, 5)]


@pytest.mark.parametrize("route", ["/api/compile", "/api/ir/emit-sv-direct", "/api/ir/build"])
def test_unrepresentable_initial_state_is_an_input_error(client: TestClient, route: str) -> None:
    """Reject the first positive value beyond Q8.8 before producing any artifact."""
    payload: dict[str, object]
    if route == "/api/ir/build":
        payload = {
            "schema_version": "studio.equation-ir-request.v1",
            "model": {
                "equations": [{"name": "v", "expression": "I"}],
                "initial_state": [{"name": "v", "value": 128.0}],
                "dt": {"value": 0.1},
            },
        }
    else:
        payload = {"equations": ["dv/dt = I"], "init": {"v": 128.0}}
    response = client.post(route, json=payload)
    assert response.status_code == 422, response.text
    reason = "initial state v=128.0 outside signed Q8.8 range [-128.0, 127.99609375]"
    assert reason in response.text
    if route == "/api/ir/build":
        with pytest.raises(EquationIRRefusal) as refused:
            build_equation_ir(EquationIRRequest.model_validate(payload))
        assert refused.value.message == response.json()["detail"]["message"]
        assert "more integer bits" in refused.value.message


@pytest.mark.parametrize("denominator", ["sqrt(-1)", "1 - cos(g)", "g * g"])
def test_direct_zero_divisor_never_queues_a_job(client: TestClient, denominator: str) -> None:
    """Both direct routes return the precise Q8.8 refusal without creating a job."""
    payload = {"equations": [f"dv/dt = I / ({denominator})"], "params": {"g": 1 / 64}}
    before = client.get("/api/studio/jobs").json()
    for route in ("/api/compile", "/api/ir/emit-sv-direct"):
        response = client.post(route, json=payload)
        assert response.status_code == 422, response.text
        assert f"divisor '{denominator}' encodes zero in Q8.8" in response.json()["detail"]
        assert client.get("/api/studio/jobs").json() == before


@pytest.mark.parametrize("denominator", ["sqrt(-1)", "sin(g)", "g * g", "I"])
def test_native_divisor_proof_refusal_has_a_receipt(client: TestClient, denominator: str) -> None:
    """Record a completed native check even when zero cannot be ruled out."""
    payload = {
        "schema_version": "studio.equation-ir-request.v1",
        "model": {
            "equations": [{"name": "v", "expression": f"I / ({denominator})"}],
            "parameters": [{"name": "g", "value": 1 / 64}],
            "dt": {"value": 0.1},
        },
    }
    response = client.post("/api/ir/build", json=payload)
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert (detail["stage"], detail["code"]) == ("lowering", "invalid_input")
    with pytest.raises(EquationIRRefusal) as refused:
        build_equation_ir(EquationIRRequest.model_validate(payload))
    assert (refused.value.stage, refused.value.code, refused.value.message) == (
        detail["stage"],
        detail["code"],
        detail["message"],
    )
    assert "divisor may encode zero" in detail["message"]
    assert "1 / I if I < 0 or I > 0 else 0" in detail["message"]
    receipt = detail["studio_job_receipt"]
    assert receipt["status"] == "completed"
    jobs = client.get("/api/studio/jobs").json()["jobs"]
    assert any(job["job_id"] == receipt["job_id"] and job["status"] == "completed" for job in jobs)


def test_native_guarded_division_replays_to_rtl(client: TestClient, tmp_path: Path) -> None:
    """Exercise the corrective branch suggested by a divisor proof refusal."""
    expression = "1 / I if I < 0 or I > 0 else 0"
    request = {
        "schema_version": "studio.equation-ir-request.v1",
        "model": {
            "equations": [{"name": "v", "expression": expression}],
            "initial_state": [{"name": "v", "value": 0.0}],
            "dt": {"value": 0.1},
        },
        "profile": {"module_name": "guarded_division"},
    }
    built = client.post("/api/ir/build", json=request)
    assert built.status_code == 200, built.text
    emitted = client.post("/api/ir/emit-sv", json={"ir_text": built.json()["ir_text"]})
    assert emitted.status_code == 200, emitted.text
    assert emitted.json()["source_replay"] == "passed"
    model = from_equations(f"dv/dt = {expression}", init={"v": 0.0}, dt=0.1)
    source = emitted.json()["systemverilog"]
    for current, step in ((-1.0, -26), (0.0, 0), (1.0, 26)):
        rows = _word_trace(source, model, "guarded_division", current, 3, 16, 8, tmp_path)
        assert rows == [["0", str(step * index)] for index in range(1, 4)]


@pytest.mark.parametrize("route", ["/api/precision", "/api/ir/cosim"])
@pytest.mark.parametrize("field", ["equations", "threshold", "reset"])
def test_compiled_divisor_refusal_points_to_the_authored_field(
    client: TestClient, route: str, field: str
) -> None:
    """Identify a lost product in Q8.8 and execute the same model in Q16.16."""
    payload = {
        "equations": ["dv/dt = I / (g*g)" if field == "equations" else "dv/dt = I"],
        "params": {"g": 1 / 64},
        "init": {"v": 0.0},
        "dt": 0.125,
        "duration": 0.25,
        "current": 1 / 64,
        "threshold": "v > 1/(g*g)" if field == "threshold" else "v > 0",
        "reset": "v = 1/(g*g)" if field == "reset" else "v = 0",
    }
    narrow = client.post(route, json={**payload, "q_format": "Q8.8"})
    assert narrow.status_code == 422, narrow.text
    detail = narrow.json()["detail"]
    assert detail["error"] == "invalid_model_input"
    assert detail["field"] == field
    assert "divisor 'g * g' encodes zero in Q8.8" in detail["reason"]

    wide = client.post(route, json={**payload, "q_format": "Q16.16"})
    assert wide.status_code == 200, wide.text
    result = wide.json()
    assert result["fixed_result"]["backend"] == "bit-true-kernel"
    expected = {"equations": [0, 0], "threshold": [1 / 512, 1 / 256], "reset": [4096, 4096]}
    for run in ("float_result", "fixed_result", "parameter_quantisation_result"):
        assert result[run]["spike_count"] == (0 if field == "threshold" else 2)
        assert result[run]["raw"]["states"]["v"] == expected[field]


@pytest.mark.parametrize("route", ["/api/precision", "/api/ir/cosim"])
@pytest.mark.parametrize(
    ("change", "field", "reasons"),
    [
        ({"dt": 0.001}, "dt", ("underflows",)),
        ({"dt": 128.0, "duration": 256.0}, "dt", ("not representable",)),
        ({"params": {"g": 0.001}}, "params.g", ("parameter g",)),
        ({"init": {"v": 0.001}}, "init.v", ("initial state v",)),
        ({"reset": "v = 0.001"}, "reset", ("constant v_reset_val",)),
        ({"threshold": "v > I / 1024"}, "threshold", ("threshold reciprocal",)),
        (
            {"params": {"g": 0.001}, "init": {"v": 0.001}},
            "params.g",
            ("parameter g", "initial state v"),
        ),
        (
            {"params": {"g": 1.0, "gain_reset_val": 200.0}},
            "params.gain_reset_val",
            ("200.0",),
        ),
    ],
)
def test_precision_reports_the_first_bad_operand_and_keeps_all_reasons(
    client: TestClient, route: str, change: dict[str, object], field: str, reasons: tuple[str, ...]
) -> None:
    """Point to the user's first field without losing other blocking diagnostics."""
    payload = {
        "equations": ["dv/dt = I + g"],
        "params": {"g": 1.0},
        "init": {"v": 0.0},
        "dt": 0.125,
        "duration": 0.25,
        "current": 1 / 64,
        "threshold": "v > 1",
        "reset": "v = 0",
        "q_format": "Q8.8",
    }
    response = client.post(route, json={**payload, **change})
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert detail["field"] == field
    assert all(reason in detail["reason"] for reason in reasons)


@pytest.mark.parametrize("route", ["/api/precision", "/api/ir/cosim"])
@pytest.mark.parametrize(
    ("expression", "current", "step"),
    [
        ("I**2", 0.5, 1 / 32),
        ("I**3", 0.5, 1 / 64),
        ("I**8", 0.5, 1 / 2048),
        ("I**(2/4)", 1.0, 1 / 8),
        ("I**(2/6)", 1.0, 1 / 8),
        ("I / 256", 0.5, 1 / 4096),
    ],
)
def test_precision_executes_folded_constants_in_a_narrow_word(
    client: TestClient, route: str, expression: str, current: float, step: float
) -> None:
    """Check actual kernel states when the source constant exceeds the Q2.14 range."""
    payload = {
        "equations": [f"dv/dt = {expression}"],
        "init": {"v": 0.0},
        "dt": 0.125,
        "duration": 0.25,
        "current": current,
        "q_format": "Q2.14",
    }
    response = client.post(route, json=payload)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["fixed_result"]["backend"] == "bit-true-kernel"
    for run in ("float_result", "fixed_result", "parameter_quantisation_result"):
        assert result[run]["raw"]["states"]["v"] == [step, 2 * step]


@pytest.mark.parametrize(
    ("expression", "reason"),
    [
        ("2**2", "literal 2"),
        ("I // 2", "literal 2"),
        ("I**True", "power exponent must be a real numeric literal"),
    ],
)
def test_precision_checks_stored_bases_and_shift_limits(
    client: TestClient, expression: str, reason: str
) -> None:
    """Keep stored bases, shift limits and the type of an exponent subject to admission."""
    response = client.post(
        "/api/precision",
        json={
            "equations": [f"dv/dt = {expression}"],
            "dt": 0.125,
            "duration": 0.25,
            "current": 0.5,
            "q_format": "Q2.14",
        },
    )
    assert response.status_code == 422, response.text
    assert response.json()["detail"]["field"] == "equations"
    assert reason in response.json()["detail"]["reason"]


@pytest.mark.parametrize(("expression", "power"), [("I**9", 0.5**9), ("I**I", 0.5**0.5)])
def test_precision_computes_general_powers_with_the_default_units(
    client: TestClient, expression: str, power: float
) -> None:
    """The fixed-point trajectory follows a power that the tables refuse."""
    response = client.post(
        "/api/precision",
        json={
            "equations": [f"dv/dt = {expression}"],
            "dt": 0.125,
            "duration": 0.25,
            "current": 0.5,
            "q_format": "Q2.14",
        },
    )
    assert response.status_code == 200, response.text
    fixed = response.json()["fixed_result"]["states"]["v"]
    assert fixed == pytest.approx([0.125 * power, 0.25 * power], abs=2 * 2.0**-14)
