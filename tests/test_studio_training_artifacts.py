# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Files registered by training runs

"""Compare the monitor's file list with the bytes registered by the worker."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import secrets
from typing import cast

from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.platform.jobs import StudioJobManager
from tests.studio_training_handoff import SHORT_RUN, returning_training
from tools.host_limits import time_limit

_BASE = "http://127.0.0.1"
_LOCAL = {"sec-fetch-site": "none"}
_LIMIT = time_limit(300)
_TORCH = importlib.util.find_spec("torch") is not None


def test_each_reader_sees_the_files_their_process_registered(tmp_path: Path) -> None:
    """Compare two separate accounts with the actual job files on a fresh service."""
    identity = tmp_path / "identities.json"
    readers = {name: secrets.token_hex(32) for name in ("alice", "bob", "operator")}
    identity.write_text(
        json.dumps(
            {
                "schema_version": "sc-neurocore.studio.identity.v1",
                "service_accounts": [
                    {
                        "principal_id": name,
                        "roles": ["studio.admin"] if name == "operator" else ["studio.viewer"],
                        "token_sha256": hashlib.sha256(key.encode()).hexdigest(),
                    }
                    for name, key in readers.items()
                ],
            }
        ),
        encoding="utf-8",
    )
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"),
        audit_log_path=str(tmp_path / "audit.jsonl"),
        identity_file_path=str(identity),
        allow_header_principal=False,
        enforce_route_policies=True,
        job_default_timeout_seconds=_LIMIT,
    )
    app = create_app(settings)
    manager = cast(StudioJobManager, app.state.studio_job_manager)
    operator = {"authorization": "Bearer " + readers["operator"]}
    owners: dict[str, str] = {}
    with TestClient(app, base_url=_BASE, headers=_LOCAL) as client:
        for name in ("alice", "bob"):
            headers = {"authorization": "Bearer " + readers[name]}
            start = client.post("/api/training/start", headers=headers, json=SHORT_RUN)
            assert start.status_code == 200
            job = start.json()["job_id"]
            owners[name] = job
            record = manager.wait(job, timeout_seconds=_LIMIT)
            assert record.owner == name
            assert record.status == ("completed" if _TORCH else "failed")
            public = client.get(f"/api/training/status/{job}", headers=headers)
            assert public.status_code == 200
            assert public.json()["artifacts"] == [
                item.to_public_dict() for item in record.artifacts
            ]
    assert owners["alice"] != owners["bob"]

    with TestClient(create_app(settings), base_url=_BASE, headers=_LOCAL) as reopened:
        for name, job in owners.items():
            headers = {"authorization": "Bearer " + readers[name]}
            listing = reopened.get("/api/training/jobs", headers=headers)
            assert listing.status_code == 200
            (row,) = listing.json()
            assert row["job_id"] == job
            status = reopened.get(f"/api/training/status/{job}", headers=headers)
            assert status.status_code == 200
            detail = reopened.get(f"/api/studio/jobs/{job}", headers=operator)
            assert detail.status_code == 200
            files = row["artifacts"]
            assert files == status.json()["artifacts"] == detail.json()["artifacts"]
            if _TORCH:
                assert {item["relative_path"] for item in files} == {
                    "training/status.json",
                    "training/evidence.json",
                    "training/model_state.json",
                    "training/model_state.pt",
                    "training/events.jsonl",
                }
            else:
                assert "PyTorch" in status.json()["error"]
                assert files == []
                for path in ("training/status.json", "training/evidence.json"):
                    missing = reopened.get(
                        f"/api/studio/jobs/{job}/artifacts/{path}", headers=operator
                    )
                    assert missing.status_code == 404
            for item in files:
                path = item["relative_path"]
                reply = reopened.get(f"/api/studio/jobs/{job}/artifacts/{path}", headers=operator)
                assert reply.status_code == 200
                assert item == {
                    "relative_path": path,
                    "size_bytes": len(reply.content),
                    "sha256": hashlib.sha256(reply.content).hexdigest(),
                }


def test_stop_while_the_trainer_returns_does_not_freeze_an_empty_list(tmp_path: Path) -> None:
    """Hold the real result until the operator requests a stop, then let it arrive."""
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"),
        audit_log_path=str(tmp_path / "audit.jsonl"),
        job_default_timeout_seconds=3 * _LIMIT,
    )
    app = create_app(settings)
    manager = cast(StudioJobManager, app.state.studio_job_manager)
    with TestClient(app, base_url=_BASE, headers=_LOCAL) as client:
        with returning_training(manager, "local") as job:
            assert manager.record(job).status == "running"
            reading = client.get(f"/api/training/status/{job}")
            assert reading.status_code == 200 and reading.json()["artifacts"] is None
            stopped = client.post("/api/training/stop", json={"job_id": job})
            assert stopped.status_code == 200 and stopped.json()["status"] == "stopping"
            assert manager.record(job).status == "cancelling"
            for pending in (
                client.get(f"/api/training/status/{job}").json(),
                client.get("/api/training/jobs").json()[0],
            ):
                assert pending["job_id"] == job and pending["status"] == "stopped"
                assert pending["artifacts"] is None
        result = manager.record(job)
        assert result.status == ("completed" if _TORCH else "failed")
        expected = [item.to_public_dict() for item in result.artifacts]
        assert {"training/status.json", "training/evidence.json"} <= {
            item.relative_path for item in result.artifacts
        }
        for final in (
            client.get(f"/api/training/status/{job}").json(),
            client.get("/api/training/jobs").json()[0],
        ):
            assert final["status"] == result.status
            assert final["artifacts"] == expected
