# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio worker-backed route contracts

"""Contract tests for Studio routes that execute through local worker jobs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import cast

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import (
    STUDIO_ACTION_EVIDENCE_SCHEMA_VERSION,
    StudioRuntimeSettings,
)
from sc_neurocore.studio.platform.jobs import (
    StudioJobManager,
    StudioJobRecord,
    StudioJobStatus,
)
from sc_neurocore.studio.platform.settings import DEFAULT_STUDIO_JOB_TIMEOUT_SECONDS


def _client_with_job_root(
    tmp_path: Path, *, job_timeout_seconds: float = 10.0
) -> tuple[FastAPI, TestClient]:
    """Create a Studio app with test-owned artifacts and a configured job deadline."""
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"),
        job_default_timeout_seconds=job_timeout_seconds,
    )
    app = create_app(settings)
    return app, TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})


def _job_manager(app: FastAPI) -> StudioJobManager:
    """Return the app-local Studio job manager."""
    return cast(StudioJobManager, app.state.studio_job_manager)


def _single_job(app: FastAPI, *, owner: str, kind: str) -> StudioJobRecord:
    """Return the single job matching the expected route owner and kind."""
    matches = [
        record
        for record in _job_manager(app).list_records()
        if record.owner == owner and record.kind == kind
    ]
    assert len(matches) == 1
    record = matches[0]
    assert record.status == "completed"
    return record


def _artifact_json(
    manager: StudioJobManager,
    record: StudioJobRecord,
    relative_path: str,
) -> dict[str, object]:
    """Read one declared worker artifact as JSON through the manager API."""
    payload = manager.read_artifact(record.job_id, relative_path)
    decoded = json.loads(payload.payload.decode("utf-8"))
    assert isinstance(decoded, dict)
    return cast(dict[str, object], decoded)


def _response_result_without_receipt(
    manager: StudioJobManager, data: dict[str, object], record: StudioJobRecord
) -> dict[str, object]:
    """Check the response receipt and return the bytes persisted by the worker."""
    receipt = data["studio_job_receipt"]
    assert isinstance(receipt, dict)
    assert receipt["schema_version"] == "studio.job-receipt.v1"
    assert receipt["job_id"] == record.job_id
    assert receipt["kind"] == record.kind
    assert receipt["status"] == "completed"
    expected_artifacts = []
    for artifact in record.artifacts:
        payload = manager.read_artifact(record.job_id, artifact.relative_path).payload
        expected_artifacts.append(
            {
                "relative_path": artifact.relative_path,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "size_bytes": len(payload),
            }
        )
    assert receipt["artifacts"] == expected_artifacts
    return {key: value for key, value in data.items() if key != "studio_job_receipt"}


def _assert_evidence_manifest(
    manager: StudioJobManager,
    record: StudioJobRecord,
    *,
    action_kind: str,
    evidence_path: str,
    classification: str,
    result: dict[str, object],
    result_path: str,
    replay_route: str,
) -> None:
    """Assert the normalized worker evidence manifest for one route."""
    evidence = _artifact_json(manager, record, evidence_path)
    expected_sha256 = hashlib.sha256(
        json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert evidence["schema_version"] == STUDIO_ACTION_EVIDENCE_SCHEMA_VERSION
    assert evidence["action_kind"] == action_kind
    assert evidence["evidence_classification"] == classification
    assert evidence["job_id"] == record.job_id
    assert evidence["payload_sha256"] == expected_sha256
    assert evidence["replay_route"] == replay_route
    assert evidence["status"] == "completed"
    artifacts = evidence["artifacts"]
    assert isinstance(artifacts, list)
    assert len(artifacts) == 1
    result_artifact = artifacts[0]
    assert isinstance(result_artifact, dict)
    assert result_artifact["relative_path"] == result_path


@pytest.mark.parametrize(
    ("status", "expected_status", "expected_detail"),
    [
        ("pending", 503, "studio_job_wait_exceeded"),
        ("timed_out", 504, "studio_job_timed_out"),
        ("failed", 500, "studio_job_failed"),
    ],
)
def test_compile_route_maps_process_worker_terminal_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: StudioJobStatus,
    expected_status: int,
    expected_detail: str,
) -> None:
    """Process-worker terminal states map to stable API failures."""
    app, client = _client_with_job_root(tmp_path)

    def _submit_process_task(
        self: StudioJobManager,
        **_kwargs: object,
    ) -> StudioJobRecord:
        return StudioJobRecord(
            job_id="route-error-job",
            kind="compiler",
            owner="studio-compiler",
            request_id=None,
            status="pending",
            execution_model="process",
            created_at_utc="2026-07-11T00:00:00Z",
        )

    def _wait(
        self: StudioJobManager,
        job_id: str,
        *,
        timeout_seconds: float | None = None,
    ) -> StudioJobRecord:
        del self, timeout_seconds
        return StudioJobRecord(
            job_id=job_id,
            kind="compiler",
            owner="studio-compiler",
            request_id=None,
            status=status,
            execution_model="process",
            created_at_utc="2026-07-11T00:00:00Z",
        )

    monkeypatch.setattr(StudioJobManager, "submit_process_task", _submit_process_task)
    monkeypatch.setattr(StudioJobManager, "wait", _wait)
    response = client.post(
        "/api/compile",
        json={"equations": ["dv/dt = I"]},
    )

    assert response.status_code == expected_status
    assert response.json()["detail"] == expected_detail


def test_synthesis_route_records_bounded_worker_job(tmp_path: Path) -> None:
    """Synthesis returns its legacy payload and persists a job result artifact."""
    app, client = _client_with_job_root(tmp_path)

    response = client.post(
        "/api/synth/run",
        json={"verilog": "module test(); endmodule", "target": "ice40"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["target"] == "ice40"
    assert "success" in data
    record = _single_job(app, owner="studio-synthesis", kind="synthesis")
    assert record.execution_model == "process"
    assert [artifact.relative_path for artifact in record.artifacts] == [
        "synthesis/result.json",
        "synthesis/evidence.json",
    ]
    assert (tmp_path / "jobs" / record.job_id / ".studio_process_payload.json").is_file()
    assert (tmp_path / "jobs" / record.job_id / ".studio_process_result.json").is_file()
    result = _response_result_without_receipt(_job_manager(app), data, record)
    assert _artifact_json(_job_manager(app), record, "synthesis/result.json") == result
    _assert_evidence_manifest(
        _job_manager(app),
        record,
        action_kind="studio.synthesis.run",
        evidence_path="synthesis/evidence.json",
        classification="synthesis",
        result=result,
        result_path="synthesis/result.json",
        replay_route="POST /api/synth/run",
    )


def test_multi_target_synthesis_route_records_bounded_worker_job(tmp_path: Path) -> None:
    """Real comparison completes within the shipped deadline and seals its artifacts."""
    app, client = _client_with_job_root(
        tmp_path, job_timeout_seconds=DEFAULT_STUDIO_JOB_TIMEOUT_SECONDS
    )

    response = client.post(
        "/api/synth/multi-target",
        json={"verilog": "module test(); endmodule"},
    )

    assert response.status_code == 200
    data = response.json()
    assert set(data) == {
        "studio_job_receipt",
        "supported",
        "target_provenance_matrix",
        "targets",
    }
    assert (
        data["target_provenance_matrix"]["schema_version"]
        == "studio.synthesis-target-provenance-matrix.v1"
    )
    assert set(data["supported"]) == {"ice40", "ecp5", "gowin", "xilinx"}
    assert set(data["targets"]) == set(data["supported"])
    assert set(data["target_provenance_matrix"]["targets"]) == set(data["supported"])
    record = _single_job(app, owner="studio-synthesis", kind="synthesis")
    assert record.execution_model == "process"
    assert [artifact.relative_path for artifact in record.artifacts] == [
        "synthesis/multi-target-result.json",
        "synthesis/multi-target-evidence.json",
    ]
    assert (tmp_path / "jobs" / record.job_id / ".studio_process_payload.json").is_file()
    assert (tmp_path / "jobs" / record.job_id / ".studio_process_result.json").is_file()
    result = _response_result_without_receipt(_job_manager(app), data, record)
    assert _artifact_json(_job_manager(app), record, "synthesis/multi-target-result.json") == result
    _assert_evidence_manifest(
        _job_manager(app),
        record,
        action_kind="studio.synthesis.multi_target",
        evidence_path="synthesis/multi-target-evidence.json",
        classification="synthesis",
        result=result,
        result_path="synthesis/multi-target-result.json",
        replay_route="POST /api/synth/multi-target",
    )


def test_multi_target_synthesis_timeout_seals_no_result(tmp_path: Path) -> None:
    """An expired comparison releases its worker without publishing partial evidence."""
    app, client = _client_with_job_root(tmp_path, job_timeout_seconds=0.01)

    response = client.post(
        "/api/synth/multi-target",
        json={"verilog": "module test(); endmodule"},
    )

    assert response.status_code == 504, response.text
    assert response.json() == {"detail": "studio_job_timed_out"}
    manager = _job_manager(app)
    (record,) = manager.list_records()
    assert (record.kind, record.owner, record.execution_model) == (
        "synthesis",
        "studio-synthesis",
        "process",
    )
    assert record.status == "timed_out"
    assert record.result is None
    assert record.artifacts == ()
    health = manager.status()
    assert health.timed_out_count == 1
    assert health.active_count == 0
    assert health.unreaped_workers == ()


def test_pnr_route_records_bounded_worker_job(tmp_path: Path) -> None:
    """PnR records its result artifact even when the external tool is absent."""
    app, client = _client_with_job_root(tmp_path)
    source_dir = tmp_path / "jobs" / "sj_source" / "synthesis"
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "terminal-netlist.json").write_text("{}", encoding="utf-8")

    response = client.post(
        "/api/synth/pnr",
        json={"json_path": "sj_source/synthesis/terminal-netlist.json", "target": "ice40"},
    )

    assert response.status_code == 200
    data = response.json()
    assert "success" in data
    record = _single_job(app, owner="studio-pnr", kind="synthesis")
    assert record.execution_model == "process"
    assert [artifact.relative_path for artifact in record.artifacts] == [
        "synthesis/pnr-result.json",
        "synthesis/pnr-evidence.json",
    ]
    assert (tmp_path / "jobs" / record.job_id / ".studio_process_payload.json").is_file()
    assert (tmp_path / "jobs" / record.job_id / ".studio_process_result.json").is_file()
    result = _response_result_without_receipt(_job_manager(app), data, record)
    assert _artifact_json(_job_manager(app), record, "synthesis/pnr-result.json") == result
    _assert_evidence_manifest(
        _job_manager(app),
        record,
        action_kind="studio.synthesis.pnr",
        evidence_path="synthesis/pnr-evidence.json",
        classification="synthesis",
        result=result,
        result_path="synthesis/pnr-result.json",
        replay_route="POST /api/synth/pnr",
    )


def test_compile_route_records_bounded_worker_job(tmp_path: Path) -> None:
    """Compiler endpoint emits its current payload through a worker artifact."""
    app, client = _client_with_job_root(tmp_path)

    response = client.post(
        "/api/compile",
        json={
            "equations": ["dv/dt = -(v - E_L) / tau_m + I / C"],
            "threshold": "v > -50",
            "reset": "v = -65",
            "params": {"E_L": -65.0, "tau_m": 10.0, "C": 1.0},
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert "module" in data["verilog"]
    assert data["chars"] > 100
    record = _single_job(app, owner="studio-compiler", kind="compiler")
    assert record.execution_model == "process"
    assert [artifact.relative_path for artifact in record.artifacts] == [
        "compiler/result.json",
        "compiler/evidence.json",
    ]
    assert (tmp_path / "jobs" / record.job_id / ".studio_process_payload.json").is_file()
    assert (tmp_path / "jobs" / record.job_id / ".studio_process_result.json").is_file()
    assert _artifact_json(_job_manager(app), record, "compiler/result.json") == data
    _assert_evidence_manifest(
        _job_manager(app),
        record,
        action_kind="studio.compile",
        evidence_path="compiler/evidence.json",
        classification="compile",
        result=data,
        result_path="compiler/result.json",
        replay_route="POST /api/compile",
    )


def test_emit_systemverilog_route_requires_ir_text(tmp_path: Path) -> None:
    """Direct IR emission rejects an empty intermediate representation."""
    _, client = _client_with_job_root(tmp_path)

    response = client.post("/api/ir/emit-sv", json={})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "ir_text"]
    assert response.json()["detail"][0]["type"] == "missing"


def test_pipeline_route_records_bounded_worker_job(tmp_path: Path) -> None:
    """Pipeline execution records a bounded compiler-family worker result."""
    app, client = _client_with_job_root(tmp_path)

    response = client.post(
        "/api/pipeline/run",
        json={"graph": {"populations": [], "projections": []}, "target": "ice40"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is False
    record = _single_job(app, owner="studio-pipeline", kind="compiler")
    assert record.execution_model == "process"
    assert [artifact.relative_path for artifact in record.artifacts] == [
        "pipeline/result.json",
        "pipeline/evidence.json",
    ]
    assert (tmp_path / "jobs" / record.job_id / ".studio_process_payload.json").is_file()
    assert (tmp_path / "jobs" / record.job_id / ".studio_process_result.json").is_file()
    assert _artifact_json(_job_manager(app), record, "pipeline/result.json") == data
    _assert_evidence_manifest(
        _job_manager(app),
        record,
        action_kind="studio.pipeline.run",
        evidence_path="pipeline/evidence.json",
        classification="compile",
        result=data,
        result_path="pipeline/result.json",
        replay_route="POST /api/pipeline/run",
    )
