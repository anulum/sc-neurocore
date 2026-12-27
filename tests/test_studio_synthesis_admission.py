# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — requests that the synthesis routes refuse before a job

"""A synthesis route names what is wrong with a request, and the history gets no job of it."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import (
    DEFAULT_STUDIO_JOB_TIMEOUT_SECONDS,
    StudioRuntimeSettings,
)
from sc_neurocore.studio.selected_rtl_evidence import selected_rtl_chain
from tests.test_studio_synthesis_terminal import selected_request

COMPILE = "compile_traceability"
PARITY = "cosim_parity"
SOURCE = (COMPILE, "source_payload")
NOT_EXACT = "Selected RTL co-simulation is not bit-exact and completed."
BAD_PARAMETERS = "Selected RTL compile source parameters are invalid."
NO_JSON = "Selected RTL compile evidence holds a value that JSON cannot carry."
SHARED_FIELDS = (
    "dt",
    "integrator",
    "model_name",
    "q_format",
    "rng_seed",
    "schema_name",
    "schema_sha256",
)


@pytest.fixture(scope="module")
def selected() -> dict[str, Any]:
    """Return the RTL of a model with both of its real records."""
    return selected_request()


@pytest.fixture
def studio(tmp_path: Path) -> Iterator[TestClient]:
    """Provide a Studio whose job history starts empty."""
    settings = StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs"))
    with TestClient(
        create_app(settings),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
        raise_server_exceptions=False,
    ) as client:
        yield client


def _changed(selected: dict[str, Any], path: tuple[str, ...], value: object) -> dict[str, Any]:
    """Return the request with one field of its documents replaced."""
    request = deepcopy(selected)
    holder = request
    for key in path[:-1]:
        holder = holder[key]
    holder[path[-1]] = value
    return request


def _refusal(studio: TestClient, route: str, request: dict[str, Any]) -> object:
    """Return the reason of a refused request after a look at the job history."""
    # json.dumps writes NaN and half of a surrogate pair, which a client library refuses.
    answer = studio.post(
        route, content=json.dumps(request), headers={"content-type": "application/json"}
    )
    assert answer.status_code == 422, answer.text
    assert studio.get("/api/studio/jobs").json()["jobs"] == []
    return answer.json()["detail"]


@pytest.mark.parametrize(
    ("path", "value", "reason"),
    [
        (
            (COMPILE, "schema_version"),
            "other.v9",
            "Selected RTL terminal requires studio.compile-traceability.v1 evidence.",
        ),
        (
            (COMPILE, "source"),
            "drawing",
            "Selected RTL terminal requires catalogue-model or authored-equation compile evidence.",
        ),
        ((COMPILE, "status"), "failed", "Selected RTL compile evidence is not completed."),
        ((COMPILE, "output"), None, "Selected RTL compile evidence is malformed."),
        (
            (COMPILE, "output", "rtl_sha256"),
            "0" * 64,
            "Selected RTL does not match the compile output digest.",
        ),
        ((COMPILE, "input_sha256"), "0" * 64, "Selected RTL compile input digest is invalid."),
        (
            (COMPILE, "traceability_sha256"),
            "0" * 64,
            "Selected RTL compile traceability digest is invalid.",
        ),
        ((*SOURCE, "dt"), 10**400, "Selected RTL compile source dt is invalid."),
        ((*SOURCE, "params"), [], BAD_PARAMETERS),
        ((*SOURCE, "params", "delta_theta"), True, BAD_PARAMETERS),
        ((*SOURCE, "params", "delta_theta"), 10**400, BAD_PARAMETERS),
        ((*SOURCE, "note"), float("nan"), NO_JSON),
        (
            (PARITY, "schema_version"),
            "other.v9",
            "Expected co-simulation schema studio.cosim-parity.v1.",
        ),
        ((PARITY, "bit_exact"), False, NOT_EXACT),
        ((PARITY, "first_mismatch"), {"cycle": 1}, NOT_EXACT),
        ((PARITY, "stress"), None, "Inconsistent stress evidence."),
        (
            (PARITY, "reference", "trace_sha256"),
            "0" * 64,
            "The requested trace digests disagree.",
        ),
        (
            (PARITY, "reference", "trace_sha256"),
            None,
            "Invalid requested reference evidence digest.",
        ),
        ((PARITY, "rtl", "trace_sha256"), "bad", "Invalid requested RTL evidence digest."),
        (
            (PARITY, "configuration"),
            None,
            "Selected RTL co-simulation evidence is malformed.",
        ),
        (
            (PARITY, "rtl", "source_sha256"),
            "0" * 64,
            "Selected RTL does not match the co-simulated source digest.",
        ),
        *(
            (
                (PARITY, "configuration", key),
                "another",
                f"Selected RTL compile/co-simulation field '{key}' does not match.",
            )
            for key in SHARED_FIELDS
        ),
        (
            (PARITY, "module_name"),
            "another_module",
            "Selected RTL compile/co-simulation module does not match.",
        ),
    ],
)
def test_the_terminal_names_the_fault_of_a_record(
    studio: TestClient,
    selected: dict[str, Any],
    path: tuple[str, ...],
    value: object,
    reason: str,
) -> None:
    """Each altered field of either record is refused with its own sentence."""
    request = _changed(selected, path, value)
    assert _refusal(studio, "/api/synth/terminal", request) == reason


def test_the_terminal_admits_the_records_of_the_studio(
    studio: TestClient, selected: dict[str, Any], tmp_path: Path
) -> None:
    """Untouched records get their job, whose result binds the same digests.

    The job's tools get the larger part of its time.
    """
    answer = studio.post("/api/synth/terminal", json=selected)
    assert answer.status_code == 200, answer.text
    evidence = {name: selected[name] for name in (COMPILE, PARITY)}
    assert answer.json()["source_chain"] == selected_rtl_chain(selected["verilog"], **evidence)
    assert len(studio.get("/api/studio/jobs").json()["jobs"]) == 1
    (request,) = (tmp_path / "jobs").glob("*/.studio_process_payload.json")
    handed = json.loads(request.read_text(encoding="utf-8"))["eda_process_wall_seconds"]
    assert handed == pytest.approx(0.9 * DEFAULT_STUDIO_JOB_TIMEOUT_SECONDS)


@pytest.mark.parametrize("route", ["/api/synth/run", "/api/synth/multi-target"])
def test_half_of_a_surrogate_pair_is_no_source_text(studio: TestClient, route: str) -> None:
    """JSON can state such a character, and no file for a tool can hold it."""
    request = {"verilog": "module m; // \ud800\nendmodule"}
    assert _refusal(studio, route, request) == "verilog source holds half of a surrogate pair"


@pytest.mark.parametrize(
    ("request_body", "reason"),
    [
        ({"job_id": "a/b"}, "PnR job_id must be a single opaque identifier"),
        ({"json_path": "../a.json"}, "PnR relative path contains a forbidden segment"),
        ({"json_path": "a\ud800.json"}, "PnR relative path holds half of a surrogate pair"),
    ],
)
def test_place_and_route_names_the_fault_of_its_input(
    studio: TestClient, request_body: dict[str, Any], reason: str
) -> None:
    """A netlist that cannot be named is refused before a job looks for it."""
    assert _refusal(studio, "/api/synth/pnr", request_body) == reason


def test_a_source_from_python_needs_whole_characters(selected: dict[str, Any]) -> None:
    """A caller without the route gets the same kind of refusal for half of a pair."""
    records = {key: selected[key] for key in ("compile_traceability", "cosim_parity")}
    with pytest.raises(AuthoredRefusal, match=r"^Selected RTL holds half of a surrogate pair\.$"):
        selected_rtl_chain(selected["verilog"] + "// \ud800", **records)


def test_a_record_from_python_needs_names_and_json_values(selected: dict[str, Any]) -> None:
    """Values that no JSON text can state are refused with the same sentences."""
    for path, value, reason in (
        ((*SOURCE, "params"), {1: 2.0}, BAD_PARAMETERS),
        ((*SOURCE, "note"), object(), NO_JSON),
    ):
        request = _changed(selected, path, value)
        with pytest.raises(AuthoredRefusal) as refused:
            selected_rtl_chain(
                request["verilog"],
                compile_traceability=request[COMPILE],
                cosim_parity=request[PARITY],
            )
        assert str(refused.value) == reason


def test_a_record_too_deep_for_the_encoder_is_refused(selected: dict[str, Any]) -> None:
    """The depth it can write depends on the stack, so the call gets a stack of a known size."""
    nested: dict[str, object] = {}
    for _ in range(100_000):  # one level takes far more than the ten bytes there are for it
        nested = {"deeper": nested}
    request = _changed(selected, (*SOURCE, "note"), nested)
    usual = threading.stack_size(1024 * 1024)
    try:
        with ThreadPoolExecutor(max_workers=1) as own_stack:
            fault = own_stack.submit(
                selected_rtl_chain,
                request["verilog"],
                compile_traceability=request[COMPILE],
                cosim_parity=request[PARITY],
            ).exception()
    finally:
        threading.stack_size(usual)
    assert isinstance(fault, AuthoredRefusal) and str(fault) == NO_JSON
