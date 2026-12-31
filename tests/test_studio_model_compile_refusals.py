# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — A refused model compile says why, before any job runs

"""A compile request the compiler refuses is answered 422 with its reason, not a failed job.

Measured before this was written: every compile the compiler refused was
answered HTTP 500 ``studio_job_failed``, with the public error "Studio job
failed.", while the job ledger kept the reason. Sent as the Studio sends it,
at each model's own step, 10 of the 64 catalogue models that offer 'Generate
RTL' were refused: nine by parameter names their schema does not know, one by
a default Q-format that cannot hold it. A map is refused too when it is
compiled at a step other than its own. One model of each kind is covered here.
"""

import json
from pathlib import Path
import re

import pytest
from starlette.testclient import TestClient

from sc_neurocore.neurons.model_profile import ProfileAdmissionError
from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.model_catalogue import get_model_detail
from sc_neurocore.studio.model_compile_configuration import (
    ModelCompileRefused,
    resolve_model_compile_configuration,
)
from sc_neurocore.studio.platform import StudioRuntimeSettings
from tests.studio_linked_installation import changed_installation, run_in_installation
from tests.studio_model_descriptor_installation import installation_with_descriptors


#: The resolver raises what a process has put into ``FAULTS``, the last one first.
_FAULTY_RESOLVER = """
FAULTS = []
_resolve = resolve_model_compile_configuration


def resolve_model_compile_configuration(*arguments, **options):
    if FAULTS:
        raise FAULTS.pop()
    return _resolve(*arguments, **options)
"""

#: Send the same request once for each fault of the service and report the answers.
_POST_UNTIL_NO_FAULT_IS_LEFT = """
import json, sys
from starlette.testclient import TestClient
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.model_compile_configuration import FAULTS
from sc_neurocore.studio.platform import StudioRuntimeSettings
folder, request = sys.argv[1], json.loads(sys.argv[2])
settings = StudioRuntimeSettings(job_root_path=f"{folder}/jobs", audit_log_path=f"{folder}/audit.jsonl")
faults = [
    ValueError("Studio model compile configuration for 'X' has invalid integration."),
    KeyError("integration"),
    TypeError("unsupported operand type(s)"),
    FileNotFoundError("schema file"),
    ZeroDivisionError("float division by zero"),
]
statuses = []
with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
    for fault in faults:
        FAULTS.append(fault)
        response = client.post(
            "/api/models/compile", json=request, headers={"Origin": "http://127.0.0.1:5173"}
        )
        statuses.append((response.status_code, len(FAULTS)))
print(json.dumps({"answers": statuses}))
"""

#: Resolve the Lapicque compile configuration in a child installation and report the refusal.
_RESOLVE_WITHOUT_A_STEP = """
import json
import sys

from sc_neurocore.neurons import universal_dsl
from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.model_compile_configuration import resolve_model_compile_configuration

detail = json.loads(sys.argv[1])
try:
    resolve_model_compile_configuration(
        {"model_name": "SCLapicqueLIFNeuron", "q_format": "Q16.16"},
        detail_getter=lambda _name: detail,
    )
except ValueError as fault:
    outcome = {"message": str(fault), "authored": isinstance(fault, AuthoredRefusal)}
else:
    outcome = {"message": None, "authored": None}
print(json.dumps({"origin": universal_dsl.__file__, **outcome}))
"""


def studio_request(
    model_name: str,
    *,
    dt: float | None = None,
    extra: dict[str, float] | None = None,
    q_format: str | None = None,
) -> dict[str, object]:
    """Build a compile request the way the Studio's 'Generate RTL' does.

    Parameters
    ----------
    model_name : str
        A catalogue model with an RTL path.
    dt : float or None
        Explicit step override. By default a display interval leaves the
        clock to the schema, and a model step is sent as dt.
    extra : dict of str to float, optional
        Parameters added to the catalogue's, such as a name no side knows.
    q_format : str, optional
        The format asked for; None asks for the model's default.

    Returns
    -------
    dict[str, object]
        The catalogue defaults, default integrator and Q-format, and any model step.
    """
    detail = get_model_detail(model_name)
    assert detail is not None
    configuration = detail["compile_configuration"]
    timebase = detail.get("timestep_parameter")
    params = {
        parameter["name"]: parameter["default"]
        for parameter in detail["params"]
        if parameter["name"] != timebase
    }
    params.update(extra or {})
    request: dict[str, object] = {
        "model_name": model_name,
        "integrator": configuration["default_integrator"],
        "q_format": configuration["default_q_format"] if q_format is None else q_format,
        "params": params,
    }
    if dt is not None:
        request["dt"] = dt
    elif detail.get("clock", {}).get("mode") != "display":
        request["dt"] = detail["dt"]
    return request


#: One model per kind of refusal: the reason's opening, the step sent (None: the model's own), any
#: parameter added, and the format asked for (None: the model's default). The map is sent 0.1, a step
#: other than its declared 1.0, as an explicit API override. AdEx is sent a parameter name
#: neither its catalogue nor its schema knows; the scaled-reset neuron is asked for Q8.8, a format the
#: reader can choose and that cannot hold its tau_2 = 200.
REFUSALS = [
    ("AdExNeuron", "Unknown schema parameter override(s): bogus", None, {"bogus": 1.0}, None),
    ("RulkovMapNeuron", "recurrence 'Rulkov Map' has no continuous timebase", 0.1, None, None),
    ("SCScaledResetAdaptiveIFNeuron", "Q8.8 cannot hold this neuron", None, None, "Q8.8"),
]


@pytest.mark.parametrize("route", ["/api/models/compile", "/api/models/cosim"])
@pytest.mark.parametrize(("model_name", "reason", "dt", "extra", "q_format"), REFUSALS)
def test_a_refused_compile_answers_422_with_its_reason_and_runs_no_job(
    tmp_path: Path,
    route: str,
    model_name: str,
    reason: str,
    dt: float | None,
    extra: dict[str, float] | None,
    q_format: str | None,
) -> None:
    """The caller is told what the compiler refused, and no job is admitted for it.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Test-owned jobs and audit location.
    route : str
        The compile or the co-simulation request surface, which resolve alike.
    model_name : str
        A model whose Studio request the compiler refuses.
    reason : str
        The opening of the reason the caller must be given.
    dt : float or None
        The step override, or None for the Studio default.
    extra : dict of str to float or None
        Parameters added to the catalogue's.
    q_format : str or None
        The format asked for; None asks for the model's default.
    """
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"),
        audit_log_path=str(tmp_path / "audit.jsonl"),
    )
    with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
        before = client.get("/api/studio/jobs").json()
        response = client.post(
            route,
            json=studio_request(model_name, dt=dt, extra=extra, q_format=q_format),
            headers={"Origin": "http://127.0.0.1:5173"},
        )
        assert response.status_code == 422, response.text
        detail = response.json()["detail"]
        assert isinstance(detail, str)
        assert detail.startswith(reason)
        assert client.get("/api/studio/jobs").json() == before


@pytest.mark.parametrize(("model_name", "reason", "dt", "extra", "q_format"), REFUSALS)
def test_each_refusal_is_an_authored_compile_refusal(
    model_name: str,
    reason: str,
    dt: float | None,
    extra: dict[str, float] | None,
    q_format: str | None,
) -> None:
    """The resolver marks each refusal as text written for the caller.

    Parameters
    ----------
    model_name : str
        A model whose Studio request the compiler refuses.
    reason : str
        The opening of the refusal's message.
    dt : float or None
        The step override, or None for the Studio default.
    extra : dict of str to float or None
        Parameters added to the catalogue's.
    q_format : str or None
        The format asked for; None asks for the model's default.
    """
    with pytest.raises(ValueError, match=re.escape(reason)) as refused:
        resolve_model_compile_configuration(
            studio_request(model_name, dt=dt, extra=extra, q_format=q_format),
            detail_getter=get_model_detail,
        )
    # The request boundary answers 422 for exactly this class. A map's missing
    # timebase is refused by the profile admission; the others by the resolver.
    assert isinstance(refused.value, AuthoredRefusal)
    expected = ProfileAdmissionError if model_name == "RulkovMapNeuron" else ModelCompileRefused
    assert type(refused.value) is expected


def test_a_server_side_configuration_fault_is_left_to_the_job(tmp_path: Path) -> None:
    """A fault that is not an authored refusal does not answer for the compiler.

    It is a fault in the server's own compile configuration or code, not the
    caller's input, so the check lets the job run, and the job records it as
    before. It must not reach the request boundary, which would answer a
    ``KeyError`` or ``TypeError`` 422 "Invalid input", as if the caller had
    sent it. The service of this installation meets one fault after another;
    its workers are processes of their own and meet none.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Test-owned installation, jobs and audit location.
    """
    source = changed_installation(
        tmp_path / "installation", "studio/model_compile_configuration.py", _FAULTY_RESOLVER
    )
    request = json.dumps(studio_request("PerfectIntegratorNeuron"))
    answer = run_in_installation(source, _POST_UNTIL_NO_FAULT_IS_LEFT, str(tmp_path), request)
    assert answer == {"answers": [[200, 0]] * 5}


def test_a_compile_the_compiler_accepts_still_runs(tmp_path: Path) -> None:
    """A model the compiler can build is not stopped by the check.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Test-owned jobs and audit location.
    """
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"),
        audit_log_path=str(tmp_path / "audit.jsonl"),
    )
    with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
        response = client.post(
            "/api/models/compile",
            json=studio_request("PerfectIntegratorNeuron"),
            headers={"Origin": "http://127.0.0.1:5173"},
        )
        assert response.status_code == 200, response.text
        assert "module sc_" in response.json()["verilog"]


@pytest.mark.parametrize("dt", [None, 1.0], ids=["schema-clock", "explicit-clock"])
def test_a_map_at_its_own_step_compiles(tmp_path: Path, dt: float | None) -> None:
    """The map compiles at its declared step with or without an explicit override.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Test-owned jobs and audit location.
    dt : float or None
        The schema step sent explicitly, or None for the Studio default.
    """
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"),
        audit_log_path=str(tmp_path / "audit.jsonl"),
    )
    request = studio_request("RulkovMapNeuron", dt=dt)
    if dt is None:
        assert "dt" not in request
    else:
        assert request["dt"] == 1.0
    with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
        response = client.post(
            "/api/models/compile", json=request, headers={"Origin": "http://127.0.0.1:5173"}
        )
        assert response.status_code == 200, response.text
        assert "module sc_" in response.json()["verilog"]
        assert response.json()["compile_configuration"]["dt"] == 1.0


def test_edited_poisson_clock_compiles_without_a_second_default_step(tmp_path: Path) -> None:
    """The Poisson constructor alias must not shadow the step selected in Studio."""
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"),
        audit_log_path=str(tmp_path / "audit.jsonl"),
    )
    request = studio_request("PoissonNeuron", dt=0.25)
    params = request["params"]
    assert isinstance(params, dict)
    assert "dt_ms" not in params
    assert request["dt"] == 0.25
    with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
        response = client.post(
            "/api/models/compile", json=request, headers={"Origin": "http://127.0.0.1:5173"}
        )
        assert response.status_code == 200, response.text
        assert "module sc_" in response.json()["verilog"]
        configuration = response.json()["compile_configuration"]
        assert configuration["dt"] == 0.25
        quantities = configuration["numeric_contract"]["quantities"]
        assert [q["rtl_value"] for q in quantities if q["name"] == "dt_ms"] == [0.25]


def test_a_schema_without_a_step_is_a_server_fault(tmp_path: Path) -> None:
    """With no step in the request, the schema or the catalogue, the fault is the server's, not the caller's.

    The catalogue detail comes from this checkout, without its step; the
    resolver runs in an installation whose own copy of the Lapicque schema
    states no integration step.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Holds the installation.
    """
    detail = get_model_detail("SCLapicqueLIFNeuron")
    assert detail is not None
    without_step = {key: value for key, value in detail.items() if key != "dt"}
    source, _descriptor = installation_with_descriptors(
        tmp_path / "installation",
        "SCLapicqueLIFNeuron",
        real_files=("studio/model_compile_configuration.py",),
        copied=("neurons/model_schemas",),
    )
    schema = source / "sc_neurocore" / "neurons" / "model_schemas" / "sc_lapicque_lif.toml"
    text = schema.read_text(encoding="utf-8")
    assert text.count("[integration]\ndt = 1.0\n") == 1
    schema.write_text(
        text.replace("[integration]\ndt = 1.0\n", "[integration]\n"), encoding="utf-8"
    )

    answer = run_in_installation(source, _RESOLVE_WITHOUT_A_STEP, json.dumps(without_step))

    assert Path(answer["origin"]).is_relative_to(source)
    assert answer["message"] == (
        "Studio model configuration field 'schema dt' must be a positive number."
    )
    assert answer["authored"] is False


def test_a_configuration_without_a_schema_name_is_a_server_fault() -> None:
    """A compile configuration that names no schema is the server's catalogue at fault, not the caller."""
    detail = get_model_detail("SCLapicqueLIFNeuron")
    assert detail is not None
    configuration = {
        key: value for key, value in detail["compile_configuration"].items() if key != "schema_name"
    }
    nameless = {**detail, "compile_configuration": configuration}
    with pytest.raises(ValueError) as fault:
        resolve_model_compile_configuration(
            {"model_name": "SCLapicqueLIFNeuron", "q_format": "Q16.16"},
            detail_getter=lambda _name: nameless,
        )
    assert str(fault.value) == (
        "Studio model configuration field 'schema_name' must be a non-empty string."
    )
    assert not isinstance(fault.value, AuthoredRefusal)
