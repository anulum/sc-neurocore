# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — a person's own analysis and scan jobs through the storage service

"""Follow and cancel own jobs over HTTP, the real storage authority and the real launcher.

Every process here has the same user, so the tests show who is let through, not that the
operating system separates the services.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from sc_neurocore.studio.api.catalogue import build_catalogue_router
from sc_neurocore.studio.api.host_jobs import build_host_jobs_router
from sc_neurocore.studio.api.jobs import build_jobs_router
from sc_neurocore.studio.api.runtime import build_studio_api_context
from sc_neurocore.studio.api.security import install_studio_security_middleware
from sc_neurocore.studio.api.simulation import build_simulation_router
from sc_neurocore.studio.platform.settings import StudioRuntimeSettings
from sc_neurocore.studio.platform.storage_configuration import StorageBoundaryConfiguration
from sc_neurocore.studio.platform.storage_isolated_jobs import IsolatedJobManager
from tests.studio_storage_generation_runs import api_runtime
from tests.studio_storage_generation_support import Authority
from tests.studio_storage_launcher_support import Launcher
from tests.test_studio_graph_jobs import terminal_record
from tests.test_studio_graph_jobs_isolated import (
    authority as authority,
    base as base,
    boundary as boundary,
    graph_worker_probe as graph_worker_probe,
    launcher as launcher,
    ledger as ledger,
)
from tests.test_studio_graph_jobs_service_faults import changed_outcome
from tests.test_studio_job_status_authz import ANALYSIS_REQUEST
from tools.host_limits import time_limit

ANALYSIS = "/api/analysis/jobs"
SCAN = "/api/models/scan/jobs"
GENERAL = "/api/studio/jobs"
BOB = {"x-studio-principal": "bob"}
OPERATOR = {"x-studio-principal": "operator", "x-studio-roles": "studio.admin"}


@pytest.fixture
def manager(
    base: Path, launcher: Launcher, authority: Authority, boundary: StorageBoundaryConfiguration
) -> IsolatedJobManager:
    """Join the job service of the API with the running authority and launcher."""
    assert launcher.process.poll() is None
    return IsolatedJobManager(
        api_runtime(base, authority),
        boundary,
        allowed_kinds=frozenset({"analysis", "model_scan"}),
        default_timeout_seconds=time_limit(120),
    )


@pytest.fixture
def client(manager: IsolatedJobManager, tmp_path: Path) -> Iterator[TestClient]:
    """Serve the routers of both addresses behind the real policy layer, alice as the caller."""
    app = FastAPI()
    context = build_studio_api_context(
        app,
        StudioRuntimeSettings(
            enforce_route_policies=True,
            job_root_path=str(tmp_path / "unused-context-jobs"),
            audit_log_path=str(tmp_path / "audit.jsonl"),
            benchmark_databank_path=str(tmp_path / "databank.jsonl"),
        ),
    )
    context.studio_job_manager = manager
    app.state.studio_job_manager = manager
    install_studio_security_middleware(app, context)
    app.include_router(build_simulation_router(context))
    app.include_router(build_catalogue_router(context))
    app.include_router(build_jobs_router(context))
    app.include_router(build_host_jobs_router(context))
    with TestClient(
        app,
        base_url="http://127.0.0.1",
        headers={"x-studio-principal": "alice", "sec-fetch-site": "none"},
    ) as requests:
        yield requests


def analysis_of_alice(client: TestClient) -> dict[str, Any]:
    """Let alice submit an analysis and return its receipt."""
    response = client.post(ANALYSIS, json=ANALYSIS_REQUEST)
    assert response.status_code == 200, response.text
    receipt: dict[str, Any] = response.json()
    assert receipt["job"]["owner"] == "alice"
    assert receipt["status_route"] == f"{ANALYSIS}/{receipt['job_id']}"
    return receipt


def test_a_person_reads_the_result_of_their_own_analysis(
    client: TestClient, manager: IsolatedJobManager
) -> None:
    """The caller gets the result; another person and the scan address get 404."""
    receipt = analysis_of_alice(client)
    route = receipt["status_route"]
    completed = terminal_record(client, route)

    assert completed["status"] == "completed", completed
    assert completed["result"]
    for address, headers in [(route, BOB), (f"{SCAN}/{receipt['job_id']}", {})]:
        assert client.get(address, headers=headers).status_code == 404
        assert client.post(address + "/cancel", headers=headers).status_code == 404
    assert client.post(route + "/cancel").json()["status"] == "completed"
    assert manager.generation_failures == {}


def scan_of_alice(client: TestClient) -> dict[str, Any]:
    """Let alice submit a catalogue scan and return its receipt."""
    response = client.post(SCAN)
    assert response.status_code == 200, response.text
    receipt: dict[str, Any] = response.json()
    assert receipt["job"]["owner"] == "alice"
    assert receipt["status_route"] == f"{SCAN}/{receipt['job_id']}"
    return receipt


def test_only_the_person_who_started_a_scan_ends_it(client: TestClient) -> None:
    """A foreign cancellation changes nothing; the caller's own ends the running worker."""
    receipt = scan_of_alice(client)
    route = receipt["status_route"]

    assert client.post(route + "/cancel", headers=BOB).status_code == 404
    assert client.post(f"{ANALYSIS}/{receipt['job_id']}/cancel").status_code == 404
    assert client.get(route).json()["status"] in {"pending", "running"}

    accepted = client.post(route + "/cancel")
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["status"] in {"cancelling", "cancelled"}
    assert terminal_record(client, route)["status"] == "cancelled"


def test_an_administrator_ends_a_foreign_scan_at_the_general_address(client: TestClient) -> None:
    """The general address asks for the role, the address on the receipt for the person."""
    receipt = scan_of_alice(client)
    route = receipt["status_route"]
    general = f"{GENERAL}/{receipt['job_id']}"

    assert client.get(general, headers=OPERATOR).json()["owner"] == "alice"
    for headers in ({}, BOB):
        assert client.post(general + "/cancel", headers=headers).status_code == 403
    assert client.post(route + "/cancel", headers=OPERATOR).status_code == 404
    assert client.get(route).json()["status"] in {"pending", "running"}

    accepted = client.post(general + "/cancel", headers=OPERATOR)
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["status"] in {"cancelling", "cancelled"}
    assert terminal_record(client, route)["status"] == "cancelled"


def test_an_administrator_reaches_a_foreign_analysis_at_the_general_address(
    client: TestClient,
) -> None:
    """The mark of an analysis job does not close the general address to the role."""
    receipt = analysis_of_alice(client)
    assert terminal_record(client, receipt["status_route"])["status"] == "completed"

    answer = client.post(f"{GENERAL}/{receipt['job_id']}/cancel", headers=OPERATOR)

    assert (answer.status_code, answer.json().get("status")) == (200, "completed")


def test_a_lost_answer_leaves_the_state_open_until_it_is_read_again(
    client: TestClient, authority: Authority
) -> None:
    """The service may have accepted the cancellation; reading and repeating are both safe."""
    route = scan_of_alice(client)["status_route"]
    authority.lose["cancel"] = 1

    lost = client.post(route + "/cancel")

    assert (lost.status_code, lost.json()["detail"]) == (
        503,
        "model_scan_job_cancellation_unavailable",
    )
    assert client.get(route).json()["status"] in {"cancelling", "cancelled"}
    assert client.post(route + "/cancel").status_code == 200
    assert terminal_record(client, route)["status"] == "cancelled"


@pytest.mark.parametrize("address", [ANALYSIS, SCAN])
def test_an_identifier_that_no_job_can_have_never_reaches_the_service(
    client: TestClient, authority: Authority, address: str
) -> None:
    """The route answers by itself, so a service that would fail is not asked."""
    authority.lose["record"] = 1

    assert client.get(f"{address}/not-a-job-id").status_code == 404
    assert client.post(f"{address}/not-a-job-id/cancel").status_code == 404
    assert authority.lose["record"] == 1


@pytest.mark.parametrize(
    ("kind", "marks"),
    [
        ("analysis", {"graph_operation": "simulate"}),
        ("compiler", {"analysis_task": "simulate"}),
    ],
    ids=["the-kind-without-the-mark", "the-mark-on-another-kind"],
)
def test_a_record_of_another_family_is_no_job_of_this_address(
    client: TestClient, authority: Authority, kind: str, marks: dict[str, str]
) -> None:
    """A job of this family has the ledger kind and the mark; its owner sees no other here."""
    admission = authority.services.admission
    assert admission is not None
    job_id = "sj_00000000000000ab"
    admission.admit(
        job_id=job_id,
        kind=kind,
        actor="alice",
        workspace="default",
        request_id=None,
        idempotency_key=None,
        experiment_sha256=None,
        admission=marks,
        execution_model="process",
    )

    assert client.get(f"{ANALYSIS}/{job_id}").status_code == 404
    assert client.post(f"{ANALYSIS}/{job_id}/cancel").status_code == 404


@pytest.mark.parametrize(
    ("reply", "expected", "detail"),
    [
        ("forbidden", 404, "analysis_job_not_found"),
        ("not_found", 404, "analysis_job_not_found"),
        ("pending", 409, "analysis_job_cancellation_refused"),
        ("malformed", 503, "analysis_job_cancellation_unavailable"),
        ("disconnect", 503, "analysis_job_cancellation_unavailable"),
    ],
)
def test_a_cancellation_names_what_the_service_answered(
    client: TestClient, authority: Authority, reply: str, expected: int, detail: str
) -> None:
    """A refused, damaged or lost answer gets its own code; a finished job stays finished."""
    route = analysis_of_alice(client)["status_route"]
    assert terminal_record(client, route)["status"] == "completed"
    if reply == "disconnect":
        authority.lose["cancel"] = 1
    elif reply == "malformed":
        authority.alter["cancel"] = lambda original: b"{}"
    else:
        authority.alter["cancel"] = lambda original: changed_outcome(original, reply)

    answer = client.post(route + "/cancel")

    assert (answer.status_code, answer.json()["detail"]) == (expected, detail)
    assert client.get(route).json()["status"] == "completed"


def test_a_damaged_record_is_an_observation_failure(
    client: TestClient, authority: Authority
) -> None:
    """The route says that the state cannot be read, and invents none."""
    route = analysis_of_alice(client)["status_route"]
    assert terminal_record(client, route)["status"] == "completed"
    authority.alter["record"] = lambda original: b"{}"

    failed = client.get(route)

    assert (failed.status_code, failed.json()["detail"]) == (
        503,
        "analysis_job_observation_unavailable",
    )
    assert client.get(route).json()["status"] == "completed"
