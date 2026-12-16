# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio training-weight route failure tests

"""Map training-weight restore failures through the public Studio API, from real states.

Each refusal comes from a real training job and its real artefacts: a stored
checkpoint record that is empty or lacks its weights artefact, a checkpoint the
job never published, a weights artefact damaged on disk after publication, and
a restore worker that outlives the job timeout. No part of Studio is replaced.

Not reached, by design, because no real record or worker produces them:

- ``training_status_unavailable`` on restore. The status is derived from the
  platform record's status enumeration, which is always a non-empty string.
- ``studio_job_wait_exceeded`` on restore. The route waits one second longer
  than the job timeout, so the supervisor has ended the job by then; only a
  supervisor stalled beyond that second would leave it running.
- ``training_weight_attach_failed`` on warm and live attach. Every error the
  attach paths return has its own mapping; the generic answer guards an error
  added later without one.
- ``Invalid input`` for a plain ``ValueError``, ``TypeError`` or ``KeyError``.
  Every check of a stored checkpoint raises an authored refusal before any
  plain error could, as the two record tests here show.
"""

from __future__ import annotations

from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from typing import cast

import pytest
from fastapi import FastAPI
from pydantic import JsonValue
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import (
    STUDIO_TRAINING_TORCH_STATE_DICT_SCHEMA_VERSION,
    TRAINING_WEIGHT_ARTIFACT_PATH,
    StudioJobContext,
    StudioJobManager,
    StudioRuntimeSettings,
    write_training_weight_checkpoint,
)

_CONFIG: dict[str, JsonValue] = {"dataset": "synthetic", "epochs": 2}

Checkpoint = Callable[[StudioJobContext], dict[str, JsonValue] | None]


def _client(tmp_path: Path, *, job_timeout_seconds: float = 10.0) -> TestClient:
    """Return a Studio client whose jobs and audit log stay in this test's directory."""
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"),
        audit_log_path=str(tmp_path / "audit" / "studio.jsonl"),
        job_default_timeout_seconds=job_timeout_seconds,
    )
    return TestClient(
        create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    )


def _manager(client: TestClient) -> StudioJobManager:
    """Return the job manager of the client's application."""
    return cast(StudioJobManager, cast(FastAPI, client.app).state.studio_job_manager)


def _weights() -> bytes:
    """Return a portable torch checkpoint like the one a training run publishes."""
    torch = pytest.importorskip("torch")
    payload = {
        "config": dict(_CONFIG),
        "final_metrics": {"train_accuracy": 0.75},
        "model_info": {"architecture": "64->10"},
        "model_state_dict": {"fc.weight": torch.zeros(2, 3), "fc.bias": torch.zeros(2)},
        "schema_version": STUDIO_TRAINING_TORCH_STATE_DICT_SCHEMA_VERSION,
    }
    buffer = BytesIO()
    torch.save(payload, buffer)
    return buffer.getvalue()


def _published(context: StudioJobContext) -> dict[str, JsonValue]:
    """Publish real weight and metadata artefacts and return their checkpoint record."""
    return write_training_weight_checkpoint(
        context,
        weights_payload=_weights(),
        config=_CONFIG,
        architecture="64->10",
        parameter_count=8,
        final_metrics={"train_accuracy": 0.75},
    ).to_public_dict()


def _training_job(manager: StudioJobManager, checkpoint: Checkpoint) -> str:
    """Run one real training job to completion and return its identifier.

    The job carries its own generous timeout, so a test may give the restore
    worker a short one without ending the source first.
    """

    def task(context: StudioJobContext) -> dict[str, object]:
        return {
            "training_status": "completed",
            "final_metrics": {"train_accuracy": 0.75},
            "weight_checkpoint": checkpoint(context),
        }

    submitted = manager.submit(
        kind="training",
        owner="studio-training",
        request_id="req-train",
        task=task,
        timeout_seconds=60.0,
    )
    completed = manager.wait(submitted.job_id, timeout_seconds=60.0)
    assert completed.status == "completed", completed.error
    return completed.job_id


def _restore(client: TestClient, source_job_id: str) -> tuple[int, str]:
    """Request a restore of one source job and return the status and body."""
    response = client.post(
        "/api/studio/training/weight-restore", json={"source_job_id": source_job_id}
    )
    return response.status_code, response.text


def _borrowed_checkpoint(manager: StudioJobManager) -> dict[str, JsonValue]:
    """Return the real checkpoint record of a job that published its weights."""
    result = manager.record(_training_job(manager, _published)).result
    assert result is not None
    return dict(cast(dict[str, JsonValue], result["weight_checkpoint"]))


def test_an_empty_stored_checkpoint_is_refused_with_its_reason(tmp_path: Path) -> None:
    """Refuse an empty checkpoint record with the authored schema refusal."""
    client = _client(tmp_path)
    source = _training_job(_manager(client), lambda _context: {})

    status, body = _restore(client, source)

    assert status == 422
    assert '"detail":"Training weight checkpoint schema is unsupported."' in body


def test_a_stored_checkpoint_without_its_weights_artefact_is_refused_with_its_reason(
    tmp_path: Path,
) -> None:
    """Refuse a checkpoint record that names no weights artefact, before reading anything."""
    client = _client(tmp_path)
    manager = _manager(client)
    incomplete = _borrowed_checkpoint(manager)
    del incomplete["weights_artifact"]
    source = _training_job(manager, lambda _context: incomplete)

    status, body = _restore(client, source)

    assert status == 422
    assert '"detail":"Training weight checkpoint requires weights_artifact."' in body


def test_a_checkpoint_the_job_never_published_is_not_found(tmp_path: Path) -> None:
    """Answer 404 when a job records a valid checkpoint but holds none of its artefacts.

    The checkpoint record is a real one, published by another job; the source
    job only records it, so its own manifest declares no weight artefact.
    """
    client = _client(tmp_path)
    manager = _manager(client)
    borrowed = _borrowed_checkpoint(manager)
    source = _training_job(manager, lambda _context: borrowed)

    status, body = _restore(client, source)

    assert status == 404
    assert '"detail":"training_weight_artifact_not_found"' in body


def test_a_weights_artefact_damaged_on_disk_is_unavailable(tmp_path: Path) -> None:
    """Answer 409 without a path when the published weights no longer match their digest."""
    client = _client(tmp_path)
    source = _training_job(_manager(client), _published)
    [weights] = [
        path
        for path in (tmp_path / "jobs").rglob(Path(TRAINING_WEIGHT_ARTIFACT_PATH).name)
        if source in path.parts
    ]
    damaged = bytearray(weights.read_bytes())
    damaged[-1] ^= 0xFF
    weights.write_bytes(bytes(damaged))

    status, body = _restore(client, source)

    assert status == 409
    assert '"detail":"training_weight_artifact_unavailable"' in body
    assert str(tmp_path) not in body
    assert weights.name not in body


def test_a_restore_that_outlives_its_job_timeout_times_out(tmp_path: Path) -> None:
    """Answer 504 when the restore worker cannot finish within the configured job timeout.

    The worker is a separate process that imports torch before it reads the
    checkpoint, which takes far longer than a quarter of a second.
    """
    client = _client(tmp_path, job_timeout_seconds=0.25)
    source = _training_job(_manager(client), _published)

    status, body = _restore(client, source)

    assert status == 504
    assert '"detail":"studio_job_timed_out"' in body
