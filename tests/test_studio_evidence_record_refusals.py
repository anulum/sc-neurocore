# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of refused evidence records

"""Send records that cannot go into an evidence bundle and read why they are refused."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.evidence_receipt import attach_evidence_receipt
from sc_neurocore.studio.evidence_refusals import EVIDENCE_OF_JOB_UNUSABLE, EvidenceRecordRefused
from sc_neurocore.studio.platform import StudioJobContext, StudioJobManager, StudioRuntimeSettings
from sc_neurocore.studio.platform.evidence_bundle_records import seal_evidence_records
from tests.studio_evidence_bundle_support import (
    _action_evidence_payload,
    _analysis_payload,
    _default_flow_attestation_payload,
    _default_flow_run_payload,
    _model_scan_response,
    _project_payload,
    _simulation_payload,
    _weight_restore_attach_response,
    _weight_restore_response,
)

from tools.host_limits import time_limit

URL = "/api/studio/evidence/bundle"

RECORDS: dict[str, tuple[Callable[[], dict[str, object]], str, str]] = {
    "simulation_results": (
        _simulation_payload,
        "run_metadata",
        "Studio simulation payload requires run metadata.",
    ),
    "analysis_results": (
        _analysis_payload,
        "analysis_metadata",
        "Studio analysis payload requires analysis metadata.",
    ),
    "model_scan_results": (
        _model_scan_response,
        "scan_metadata",
        "Studio model-scan payload requires scan metadata.",
    ),
    "weight_restore_results": (
        _weight_restore_response,
        "materialization",
        "Training weight restore evidence requires materialization.",
    ),
    "weight_restore_attach_results": (
        _weight_restore_attach_response,
        "target_parameter_count",
        "Training weight restore attach parameter count is invalid.",
    ),
    "default_flow_runs": (
        _default_flow_run_payload,
        "action_order",
        "Studio default-flow run payload requires action order.",
    ),
    "default_flow_attestations": (
        _default_flow_attestation_payload,
        "plan_fingerprint_sha256",
        "Studio default-flow attestation payload requires SHA-256 fingerprints.",
    ),
}


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    """Serve a Studio with its own job folder."""
    app = create_app(
        StudioRuntimeSettings(
            job_root_path=str(tmp_path / "jobs"), job_default_timeout_seconds=time_limit(30)
        )
    )
    with TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}) as studio:
        yield studio


def _manager(client: TestClient) -> StudioJobManager:
    """Return the job manager behind the client."""
    return cast(StudioJobManager, cast(Any, client.app).state.studio_job_manager)


def _refused(client: TestClient, body: dict[str, object]) -> dict[str, object]:
    """Send a request that starts no job and return the detail of its answer."""
    response = client.post(
        URL,
        content=json.dumps({"include_audit": False, **body}),
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 422, response.text
    assert _manager(client).list_records() == ()
    detail: dict[str, object] = response.json()["detail"]
    assert detail.pop("error") == "evidence_record_refused"
    return detail


@pytest.mark.parametrize("field", RECORDS)
def test_a_damaged_record_is_named_with_its_reason(client: TestClient, field: str) -> None:
    """The answer gives the field, the position and the reason, and no job starts."""
    valid, missing, reason = RECORDS[field]
    damaged = valid()
    del damaged[missing]
    assert _refused(client, {field: [valid(), damaged]}) == {
        "field": field,
        "index": 1,
        "reason": reason,
    }


@pytest.mark.parametrize("field", RECORDS)
def test_a_number_that_json_does_not_have_is_refused(client: TestClient, field: str) -> None:
    """A result with NaN is the fault of its sender and not of the server."""
    valid = RECORDS[field][0]
    detail = _refused(client, {field: [valid() | {"extra": [float("nan")]}]})
    assert (detail["field"], detail["index"]) == (field, 0)
    assert str(detail["reason"]).endswith("must be JSON.")


def test_a_number_that_a_browser_would_change_is_refused(client: TestClient) -> None:
    """A browser reads this integer as another one, so its digest could not be checked."""
    number = 2**60 + 1
    detail = _refused(client, {"analysis_results": [_analysis_payload() | {"extra": number}]})
    assert (detail["field"], detail["index"]) == ("analysis_results", 0)
    assert str(number) in str(detail["reason"])


def test_a_replay_that_is_not_json_is_refused(client: TestClient) -> None:
    """The replay metadata is no list, so the answer has no position."""
    assert _refused(client, {"command_replay": {"limit": float("inf")}}) == {
        "field": "command_replay",
        "index": None,
        "reason": "Studio command replay must be JSON.",
    }


def test_an_attestation_of_another_run_is_refused(client: TestClient) -> None:
    """The attestation is compared with the run that came with it."""
    other = _default_flow_attestation_payload() | {"run_fingerprint_sha256": "0" * 64}
    assert _refused(
        client,
        {"default_flow_runs": [_default_flow_run_payload()], "default_flow_attestations": [other]},
    ) == {
        "field": "default_flow_attestations",
        "index": 0,
        "reason": "Studio default-flow attestation payload does not match supplied run.",
    }


def test_records_that_contradict_each_other_are_refused_together(client: TestClient) -> None:
    """The answer blames no single field, but its reason names the record and the value."""
    attach = _weight_restore_attach_response() | {"target_architecture": "64->999->10"}
    detail = _refused(
        client,
        {
            "weight_restore_results": [_weight_restore_response()],
            "weight_restore_attach_results": [attach, attach],
        },
    )
    assert (detail["field"], detail["index"]) == (None, None)
    reason = str(detail["reason"])
    assert reason.startswith("Studio evidence bundle contradicts itself: ")
    assert "evidence/training-weight-restore-attaches/000.json scope_mismatch" in reason
    assert "; evidence/training-weight-restore-attaches/001.json scope_mismatch" in reason
    assert "64->999->10" in reason


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"schema_version": "v0"}, "Evidence receipt schema 'v0' is not the contract"),
        ({"schema_version": "v" * 5000}, "Evidence receipt schema 'vvvv"),
        ({"seal_sha256": "?"}, "An evidence receipt requires a SHA-256 seal."),
    ],
)
def test_a_receipt_that_cannot_be_read_is_refused(
    client: TestClient, change: dict[str, str], reason: str
) -> None:
    """The answer quotes the receipt, but never more than a page of it."""
    record = attach_evidence_receipt(
        _simulation_payload(), lane="simulation", status="completed", binding="produced", scope={}
    )
    key = next(iter(set(record) - set(_simulation_payload())))
    record[key] = cast(dict[str, object], record[key]) | change
    detail = _refused(client, {"simulation_results": [record]})
    assert (detail["field"], detail["index"]) == ("simulation_results", 0)
    assert str(detail["reason"]).startswith(reason)
    assert len(str(detail["reason"])) <= 1000


def test_too_much_data_is_refused_before_a_record_is_read(tmp_path: Path) -> None:
    """The size limit protects the server from checking a very large record."""
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"), evidence_max_input_bytes=2000
    )
    with TestClient(
        create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    ) as client:
        body = {"simulation_results": [{"unknown": "x" * 2000}], "include_audit": False}
        response = client.post(URL, json=body)
        assert response.status_code == 413
        assert response.json() == {"detail": "studio_evidence_input_limit_exceeded"}


def test_every_kind_of_record_goes_into_one_bundle(client: TestClient) -> None:
    """The records that the other tests damage are accepted as they are."""
    body = {field: [valid()] for field, (valid, _, _) in RECORDS.items()}
    response = client.post(URL, json={"include_audit": False, **body})
    assert response.status_code == 200, response.text
    assert response.json()["summary"]["chain_verdict_counts"] == {
        "missing_dependency": 1,
        "verified": 6,
    }


def test_a_project_without_a_version_names_the_project_field() -> None:
    """A project is read from the store, so its argument has no position."""
    with pytest.raises(EvidenceRecordRefused, match="requires a project version") as refused:
        seal_evidence_records(project_payload=_project_payload() | {"version": ""})
    assert (refused.value.source, refused.value.index) == ("project_payload", None)


@pytest.mark.parametrize("damage", ["unreadable", "contradicting"])
def test_damaged_evidence_of_a_job_gives_a_fixed_reason(client: TestClient, damage: str) -> None:
    """The caller learns what to do, and the details stay with the failed job."""
    manager = _manager(client)

    def source(context: StudioJobContext) -> dict[str, object]:
        """Write action evidence that does not fit to its own receipt or its schema."""
        evidence = _action_evidence_payload(context.job_id)
        if damage == "unreadable":
            evidence["action_kind"] = ""
        else:
            evidence = attach_evidence_receipt(
                evidence, lane="compile", status="completed", binding="produced", scope={}
            )
            evidence["principal_id"] = "changed later"
        context.write_artifact("compiler/evidence.json", json.dumps(evidence))
        return {}

    stored = manager.submit(kind="compiler", owner="studio-compiler", request_id=None, task=source)
    assert manager.wait(stored.job_id, timeout_seconds=time_limit(20.0)).status == "completed"
    response = client.post(URL, json={"job_ids": [stored.job_id], "include_audit": False})
    (failed,) = [r for r in manager.list_records() if r.job_id != stored.job_id]
    assert failed.status == "failed"
    assert response.status_code == 500
    assert response.json()["detail"] == {
        "error": "studio_job_failed",
        "message": EVIDENCE_OF_JOB_UNUSABLE,
        "job_id": failed.job_id,
    }


def test_a_job_named_twice_is_refused(client: TestClient) -> None:
    """Both copies would have the same paths, so a download would find two of seven files."""
    manager = _manager(client)
    stored = [
        manager.submit(kind="compiler", owner="studio-compiler", request_id=None, task=_no_result)
        for _ in range(2)
    ]
    first, second = (job.job_id for job in stored)
    for job_id in (first, second):
        assert manager.wait(job_id, timeout_seconds=time_limit(20.0)).status == "completed"

    response = client.post(URL, json={"job_ids": [first, second, first], "include_audit": False})

    assert response.status_code == 422, response.text
    assert response.json()["detail"] == {
        "error": "evidence_record_refused",
        "reason": f"Job {first} is named more than once. Name every job once.",
        "field": "job_ids",
        "index": 2,
    }
    assert {record.job_id for record in manager.list_records()} == {first, second}


def _no_result(_context: StudioJobContext) -> dict[str, object]:
    """Finish a job that leaves no file."""
    return {}


def test_an_earlier_bundle_goes_into_a_new_one(client: TestClient) -> None:
    """The evidence inside a bundle still belongs to the job that produced it."""
    manager = _manager(client)
    compiled = client.post(
        "/api/compile",
        json={
            "equations": ["dv/dt = -(v - E_L) / tau_m + I / C"],
            "threshold": "v > -50",
            "reset": "v = -65",
            "params": {"E_L": -65.0, "tau_m": 10.0, "C": 1.0},
        },
    )
    assert compiled.status_code == 200, compiled.text
    (compile_job,) = (record.job_id for record in manager.list_records())

    selected = [compile_job]
    for depth in range(1, 4):
        response = client.post(URL, json={"job_ids": selected, "include_audit": False})
        assert response.status_code == 200, response.text
        bundle = response.json()
        # Each bundle holds the one before it and the job itself.
        assert bundle["summary"]["evidence_classification_counts"] == {"compile": depth}
        assert bundle["summary"]["chain_verified"] is True
        assert len(set(bundle["artifact_paths"])) == len(bundle["artifact_paths"])
        selected = [bundle["job_id"], compile_job]


def test_evidence_of_another_job_inside_a_bundle_is_refused(client: TestClient) -> None:
    """A copy whose path names one job and whose content names another proves nothing."""
    manager = _manager(client)

    def source(context: StudioJobContext) -> dict[str, object]:
        """Write a copy below the name of a job that did not make it."""
        evidence = _action_evidence_payload("first")
        path = "evidence/jobs/second/artifacts/compiler/evidence.json"
        context.write_artifact(path, json.dumps(evidence))
        return {}

    stored = manager.submit(kind="evidence", owner="studio-evidence", request_id=None, task=source)
    assert manager.wait(stored.job_id, timeout_seconds=time_limit(20.0)).status == "completed"
    response = client.post(URL, json={"job_ids": [stored.job_id], "include_audit": False})
    assert response.status_code == 500
    assert response.json()["detail"]["message"] == EVIDENCE_OF_JOB_UNUSABLE
