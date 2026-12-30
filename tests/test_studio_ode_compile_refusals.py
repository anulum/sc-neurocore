# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — A refused equation compile says why, before any job runs

"""An equation compile the parser refuses is answered 422 with its reason, not a failed job.

Measured before this was written: with the reset garbled to
``v = -65 = (-v + 1) / 10``, the ODE editor's 'Generate RTL' (``POST
/api/compile``) was answered HTTP 500 ``studio_job_failed``, with the public
error "Studio job failed.", while the job ledger kept the parser's reason. A
garbled threshold and an equation that is not an ODE were answered the same
way. Each is refused by the equation parse the worker runs before the RTL
emitter, with text written for the caller. The RTL emitter's own refusals (a name
the RTL has no signal for, an unknown function, a reset of a name that is not a
state) were answered the same way; the check now runs the worker's whole compile.
"""

from pathlib import Path
from typing import Any, cast

from fastapi import FastAPI, HTTPException
import httpx2
import pytest
from starlette.testclient import TestClient

from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.api.compiler import refuse_equations_before_admission
from sc_neurocore.studio.api.schemas import CompileRequest
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioJobManager, StudioRuntimeSettings
from sc_neurocore.studio.platform.compile_process import (
    COMPILE_PROCESS_TASK,
    compile_equation_payload,
)
from tests.studio_code_observer import code_starts
from tools.host_limits import time_limit

#: The ODE editor's request with every field valid; each refusal changes one field.
VALID: dict[str, Any] = {
    "equations": ["dv/dt = (-v + 1) / 10"],
    "threshold": "v > 0.9",
    "reset": "v = 0",
    "params": {},
    "init": {"v": 0.0},
}

#: A blank text in each place that takes one; the direct route reads each one its own way.
BLANKS: list[tuple[dict[str, Any], str]] = [
    ({"equations": ["dv/dt = -v", ""]}, "equations holds a blank text; write an equation in each"),
    ({"equations": [" \t"]}, "equations holds a blank text; write an equation in each"),
    ({"module_name": ""}, "module_name is blank; write a name or leave the field out"),
    ({"module_name": "  "}, "module_name is blank; write a name or leave the field out"),
    ({"params": {"": 1.0}}, "params holds a value under a blank name"),
    ({"init": {"v": 0.0, " ": 1.0}}, "init holds a value under a blank name"),
]

#: One garbled field each, with the whole reason the caller must be given.
REFUSALS: list[tuple[dict[str, Any], str]] = [
    ({"equations": [" ; "]}, "at least one equation is required"),
    (
        {"equations": ["dv/dt = v != v"]},
        "Unsupported comparison: compiled comparisons require <, <=, > or >=",
    ),
    (
        {"threshold": "v == 0"},
        "Unsupported comparison: compiled comparisons require <, <=, > or >=",
    ),
    (
        {"reset": "v = 0 < v != 1"},
        "Unsupported comparison: compiled comparisons require <, <=, > or >=",
    ),
    (
        {"equations": ["dv/dt = v and v"]},
        "'and' / 'or' operands must be comparisons in compiled equations",
    ),
    (
        {"threshold": "v > 1 or v"},
        "'and' / 'or' operands must be comparisons in compiled equations",
    ),
    ({"reset": "v = not (v >= 0)"}, "Unsupported unary op: 'not' cannot be compiled"),
    ({"threshold": "v > 1j"}, "Compiled equations require real numeric literals"),
    ({"equations": ["dv/dt = None"]}, "Compiled equations require real numeric literals"),
    (
        {"equations": ["dv/dt = [v]"]},
        "Unsupported AST node for Verilog: compiled equations require scalar values",
    ),
    (
        {"reset": "v = (v, 0)"},
        "Unsupported AST node for Verilog: compiled equations require scalar values",
    ),
    ({"equations": ["dv/dt = v % v"]}, "Modulo divisor must be a positive numeric literal"),
    ({"threshold": "v % 0 > 0"}, "Modulo divisor must be a finite positive numeric literal"),
    (
        {"reset": "v = v % 0.001"},
        "reset v modulo divisor=0.001 rounds to zero in signed Q8.8 range [-128.0, 127.99609375]. "
        "Use more fractional bits. Smallest signed format for stored operands: Q2.9 (11 bits).",
    ),
    (
        {"equations": ["dv/dt = v % 128"]},
        "equation v modulo divisor=128.0 outside signed Q8.8 range [-128.0, 127.99609375]. "
        "Use more integer bits. Smallest signed format for stored operands: Q9.3 (12 bits).",
    ),
    (
        {"equations": ["dv/dt = v / 0.001"]},
        "equation v reciprocal=1000.0 outside signed Q8.8 range [-128.0, 127.99609375]. "
        "Use more integer bits. Smallest signed format for stored operands: Q11.3 (14 bits).",
    ),
    (
        {"equations": ["dv/dt = v // 3"]},
        "Floor divisor must be a positive integer power-of-two literal",
    ),
    ({"reset": "v = v // v"}, "Floor divisor must be a positive integer power-of-two literal"),
    ({"threshold": "v // 128 > 0"}, "Floor divisor 128 exceeds fixed-point maximum 127.99609375"),
    (
        {"equations": ["dv/dt = v / 1e-320"]},
        "Division by this literal produces a non-finite reciprocal",
    ),
    (
        {"equations": ["dv/dt = v[0]"]},
        "Compiled equations use scalar values and cannot index or slice them",
    ),
    (
        {"reset": "v = v[1:2]"},
        "Compiled equations use scalar values and cannot index or slice them",
    ),
    (
        {"equations": ["dv/dt = v / tau"], "params": {"tau": 0.0}},
        "equation v: divisor 'tau' encodes zero in Q8.8; "
        "use a nonzero divisor or a format that preserves it",
    ),
    (
        {"threshold": "v / 0 > 1"},
        "threshold: divisor '0' encodes zero in Q8.8; "
        "use a nonzero divisor or a format that preserves it",
    ),
    (
        {"reset": "v = v / gain", "params": {"gain": 0.001}},
        "reset v: divisor 'gain' encodes zero in Q8.8; "
        "use a nonzero divisor or a format that preserves it",
    ),
    ({"reset": "v = -65 = (-v + 1) / 10"}, "Invalid equation syntax: '-65 = (-v + 1) / 10'"),
    ({"threshold": "v >"}, "Invalid equation syntax: 'v >'"),
    ({"equations": ["v = 1"]}, "Cannot parse equation: 'v = 1'. Expected 'd<var>/dt = <expr>'"),
    (
        {"equations": ["dv/dt = -v / tau"]},
        "the equation reads 'tau', which is not a state, a parameter or a constant of "
        "this neuron; the RTL has no signal for it",
    ),
    (
        {"equations": ["dv/dt = frobnicate(v)"]},
        "Unsupported function 'frobnicate' in Verilog compilation.",
    ),
    (
        {"equations": ["dv/dt = poisson(v)"]},
        "poisson() needs a constant mean in compiled expressions, got 'v'; poisson_grid() takes "
        "a variable mean on a 1/16 grid",
    ),
    ({"threshold": "v > poisson(101)"}, "poisson() mean must be in [0, 100], got 101.0"),
    (
        {"equations": ["dv/dt = v.real"]},
        "Compiled equations use real scalar values and cannot read '.real'",
    ),
    (
        {"equations": ["dv/dt = tanh(v)"], "params": {"tanh": 1.0}},
        "Function 'tanh' is shadowed by a numeric binding",
    ),
    ({"equations": ["dv/dt = abs(v, 1)"]}, "Function abs takes exactly 1 argument(s), got 2"),
    ({"equations": ["dv/dt = min()"]}, "Function min takes at least 2 argument(s), got 0"),
    ({"equations": ["dv/dt = min(v, max())"]}, "Function max takes at least 2 argument(s), got 0"),
    ({"threshold": "abs() > 0"}, "Function abs takes exactly 1 argument(s), got 0"),
    ({"reset": "v = clip()"}, "Function clip takes exactly 3 argument(s), got 0"),
    ({"reset": "w = 0"}, "the reset assigns 'w', which is not a state of this neuron"),
    (
        {"equations": ["dv/dt = v / τ"], "params": {"τ": 5.0}},
        "Invalid parameter name: 'τ'. A hardware name has 1 to 64 ASCII letters, digits and "
        "underscores, and no digit comes first.",
    ),
    (
        {"equations": ["dv/dt = 0", "dend/dt = 0"]},
        "Invalid state variable: 'end'. It is a reserved word of Verilog.",
    ),
]


def studio_client(tmp_path: Path) -> TestClient:
    """Build a Studio client whose jobs and audit log live under the test's directory.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Test-owned jobs and audit location.

    Returns
    -------
    starlette.testclient.TestClient
        A client for an app with test-owned runtime settings.
    """
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"),
        audit_log_path=str(tmp_path / "audit.jsonl"),
    )
    return TestClient(create_app(settings), base_url="http://127.0.0.1")


def post_compile(client: TestClient, request: dict[str, Any]) -> httpx2.Response:
    """Send an equation compile the way the ODE editor's 'Generate RTL' does.

    Parameters
    ----------
    client : starlette.testclient.TestClient
        The Studio client.
    request : dict[str, Any]
        The compile request body.

    Returns
    -------
    httpx2.Response
        The HTTP response.
    """
    return client.post("/api/compile", json=request, headers={"Origin": "http://127.0.0.1:5173"})


@pytest.mark.parametrize(("change", "reason"), REFUSALS + BLANKS)
def test_a_refused_equation_compile_answers_422_with_its_reason_and_runs_no_job(
    tmp_path: Path, change: dict[str, Any], reason: str
) -> None:
    """The caller is told what the parser refused, and no job is admitted for it.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Test-owned jobs and audit location.
    change : dict[str, Any]
        The garbled field.
    reason : str
        The whole reason the caller must be given.
    """
    with studio_client(tmp_path) as client:
        before = client.get("/api/studio/jobs").json()
        response = post_compile(client, {**VALID, **change})
        assert response.status_code == 422, response.text
        assert response.json() == {"detail": reason}
        assert client.get("/api/studio/jobs").json() == before


@pytest.mark.parametrize(
    ("change", "unit"),
    [
        ({"equations": ["dv/dt = arctan(v)"]}, "arctan"),
        ({"threshold": "softplus(v) > 1"}, "softplus"),
        ({"reset": "v = atan2(v, v)"}, "atan2"),
        ({"equations": ["dv/dt = v ** 9"]}, "power"),
    ],
)
def test_functions_that_the_tables_lack_compile_by_default(
    tmp_path: Path, change: dict[str, Any], unit: str
) -> None:
    """The editor's request names no lowering, and the default units compute these calls.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Test-owned jobs and audit location.
    change : dict[str, Any]
        The field that calls the function.
    unit : str
        The function unit in the generated circuit.
    """
    with studio_client(tmp_path) as client:
        response = post_compile(client, {**VALID, **change})
    assert response.status_code == 200, response.text
    assert f"v2 function unit: {unit}" in response.json()["verilog"]


@pytest.mark.parametrize(("change", "reason"), REFUSALS)
def test_the_direct_route_gives_the_reason_of_the_equation_compile(
    tmp_path: Path, change: dict[str, Any], reason: str
) -> None:
    """The route that emits without a job names the same fault with the same text.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Test-owned jobs and audit location.
    change : dict[str, Any]
        The garbled field.
    reason : str
        The whole reason the caller must be given.
    """
    with studio_client(tmp_path) as client:
        response = client.post(
            "/api/ir/emit-sv-direct",
            json={**VALID, **change},
            headers={"Origin": "http://127.0.0.1:5173"},
        )
    assert (response.status_code, response.json()) == (422, {"detail": reason})


@pytest.mark.parametrize(("change", "reason"), REFUSALS + BLANKS)
def test_the_check_refuses_what_the_worker_compile_refuses(
    change: dict[str, Any], reason: str
) -> None:
    """The check and the worker's compile refuse the same payload with the same text.

    The worker's refusal is an authored one, the class the check answers 422.

    Parameters
    ----------
    change : dict[str, Any]
        The garbled field.
    reason : str
        The whole refusal message.
    """
    request = CompileRequest(**{**VALID, **change})
    with pytest.raises(AuthoredRefusal) as compiled:
        compile_equation_payload(request.model_dump())
    with pytest.raises(HTTPException) as checked:
        refuse_equations_before_admission(request)
    assert checked.value.status_code == 422
    assert checked.value.detail == str(compiled.value) == reason


@pytest.mark.parametrize(
    "request_body",
    [
        VALID,
        {**VALID, "equations": [" dv/dt = -w / tau ;; dw/dt = v ; "], "params": {"tau": 10.0}},
        {**VALID, "module_name": "sc_named_module"},
    ],
    ids=["one-ode", "semicolon-joined", "module-name"],
)
def test_the_check_runs_the_worker_compile_on_the_payload_the_job_receives(
    request_body: dict[str, Any],
) -> None:
    """The check compiles exactly what the job is given, so it never refuses what the job accepts.

    The real compile stays in place and is only observed, under the name the
    check calls it by, with a copy of the payload it starts with.

    Parameters
    ----------
    request_body : dict[str, Any]
        A request the worker compiles.
    """
    import sc_neurocore.studio.api.compiler as compiler_routes

    assert vars(compiler_routes)["compile_equation_payload"] is compile_equation_payload
    request = CompileRequest(**request_body)
    with code_starts(compile_equation_payload, arguments=("payload",)) as starts:
        refuse_equations_before_admission(request)
    assert starts == [{"payload": request.model_dump()}]


def test_the_compile_task_names_the_module_it_is_given() -> None:
    """The shared compile emits the module under the payload's name, as the job returns it."""
    request = CompileRequest(**{**VALID, "module_name": "sc_named_module"})
    compiled, verilog = compile_equation_payload(request.model_dump())
    assert compiled.module_name == "sc_named_module"
    assert "module sc_named_module" in verilog


def test_internal_payload_failure_stays_private(tmp_path: Path) -> None:
    """A server-side loss of equations after validation stays a private worker fault.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Test-owned jobs and audit location.
    """
    request = CompileRequest(**VALID)
    request.equations.clear()
    with pytest.raises(ValueError, match="must be a non-empty list") as raised:
        compile_equation_payload(request.model_dump())
    assert not isinstance(raised.value, AuthoredRefusal)
    refuse_equations_before_admission(request)
    with studio_client(tmp_path) as client:
        manager = cast(StudioJobManager, cast(FastAPI, client.app).state.studio_job_manager)
        submitted = manager.submit_process_task(
            kind="compiler",
            owner="studio-compiler",
            request_id=None,
            task_path=COMPILE_PROCESS_TASK,
            payload=request.model_dump(),
            timeout_seconds=time_limit(60),
        )
        record = manager.wait(submitted.job_id, timeout_seconds=time_limit(120))
        assert record.status == "failed"
        assert str(raised.value) in str(record.error)
        jobs = client.get("/api/studio/jobs").json()["jobs"]
        assert [(job["kind"], job["status"], job["error"]) for job in jobs] == [
            ("compiler", "failed", "Studio job failed.")
        ]


def test_result_storage_failure_is_a_failed_job(tmp_path: Path) -> None:
    """A valid compile that exceeds storage limits still reports a job failure.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Test-owned jobs and audit location.
    """
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"),
        audit_log_path=str(tmp_path / "audit.jsonl"),
        job_max_artifact_bytes=1,
    )
    with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
        response = post_compile(client, VALID)
        assert response.status_code == 500, response.text
        jobs = client.get("/api/studio/jobs").json()["jobs"]
        assert response.json()["detail"] == {
            "error": "studio_job_failed",
            "message": "Studio job artifact exceeds configured size limit.",
            "job_id": jobs[0]["job_id"],
        }
        assert [(job["kind"], job["status"], job["error"]) for job in jobs] == [
            ("compiler", "failed", "Studio job artifact exceeds configured size limit.")
        ]


def test_explicit_v2_profile_replays_and_emits(tmp_path: Path) -> None:
    """Exercise the explicit Studio profile for functions the ODE route refuses.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Test-owned jobs and audit location.
    """
    headers = {"Origin": "http://127.0.0.1:5173"}
    with studio_client(tmp_path) as client:
        built = client.post(
            "/api/ir/build",
            headers=headers,
            json={
                "schema_version": "studio.equation-ir-request.v1",
                "model": {
                    "equations": [{"name": "v", "expression": "arctan(v) + softplus(v)"}],
                    "initial_state": [{"name": "v", "value": 0.0}],
                    "dt": {"value": 0.1},
                },
                "profile": {"function_lowering": "v2", "module_name": "nonlinear_cell"},
            },
        )
        assert built.status_code == 200, built.text
        emitted = client.post(
            "/api/ir/emit-sv", headers=headers, json={"ir_text": built.json()["ir_text"]}
        )
        assert emitted.status_code == 200, emitted.text
        assert emitted.json()["source_replay"] == "passed"
        assert "module nonlinear_cell" in emitted.json()["systemverilog"]


@pytest.mark.parametrize(
    "request_body",
    [
        VALID,
        {**VALID, "threshold": "0 < v < 1 or (v >= 2 and v <= 3)"},
        {**VALID, "equations": ["dv/dt = (v % 2.5) // 2"]},
        {**VALID, "equations": ["dv/dt = v / 0.01"]},
        {**VALID, "equations": ["dv/dt = v / v"]},
        {**VALID, "equations": ["dv/dt = -w; dw/dt = v"], "init": {"v": 0.0, "w": 0.0}},
    ],
    ids=[
        "one-ode",
        "nested-predicate",
        "period-and-shift",
        "reciprocal",
        "live-divisor",
        "semicolon-joined",
    ],
)
def test_an_equation_compile_the_parser_accepts_still_runs(
    tmp_path: Path, request_body: dict[str, Any]
) -> None:
    """A request the worker compiles is not stopped by the check.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Test-owned jobs and audit location.
    request_body : dict[str, Any]
        A valid request; the second joins two ODEs with ';' in one string.
    """
    with studio_client(tmp_path) as client:
        response = post_compile(client, request_body)
        assert response.status_code == 200, response.text
        assert "module sc_neuron" in response.json()["verilog"]
