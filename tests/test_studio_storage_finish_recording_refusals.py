# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Storage finish refusals for recording artefacts

"""Hold the storage authority's recording finish to the bytes it declared.

A recording job's artefact streams straight into the sealed job directory under
the job's own admitted byte ceiling. Bytes that differ from the declared
digest, and a different artefact already holding the path, are refused with a
reason and the job stays unfinished; nothing the client sent replaces sealed
content. A finish for a job the authority does not hold reads no recording
ceiling and is refused like any unknown job. A recording read from a real
worker spool into its verified private copy is sent frame by frame and sealed
byte for byte.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path

from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.jobs_ledger_supervisor import supervisor_identity
from sc_neurocore.studio.platform.jobs_shared_admission import SharedJobAdmission
from sc_neurocore.studio.platform.recording_artifact import RecordingArtifact
from sc_neurocore.studio.platform.storage_finish import serve_finish
from sc_neurocore.studio.platform.storage_finish_client import (
    RESULT_NAME,
    FinishPayload,
    exchange_finish,
    spool_finish_request,
)
from sc_neurocore.studio.platform.storage_finish_protocol import (
    StorageFinishRequest,
    StorageFinishResponse,
)
from tests.studio_storage_finish_support import request, started, stop
from tests.studio_storage_supervision_support import JOB, exchange, start
from tests.studio_storage_supervision_support import clock as clock
from tests.studio_storage_supervision_support import ledger as ledger
from tools.host_limits import time_limit

FRAME = 4096
RECORDING_LIMIT = 64 * 1024
OUTPUT = "recording.npy"


def _started_recording_job(ledger: StudioJobLedger) -> subprocess.Popen[bytes]:
    """Admit an inspection recording job with its own byte ceiling and start a real worker."""
    ledger.path.parent.chmod(0o700)
    SharedJobAdmission(ledger, max_concurrent=2, max_queued=0).admit(
        job_id=JOB,
        kind="analysis",
        actor="operator",
        workspace="default",
        request_id=None,
        idempotency_key=None,
        experiment_sha256=None,
        admission={"recording_action": "inspect", "recording_max_bytes": RECORDING_LIMIT},
        execution_model="process",
        supervisor=supervisor_identity(),
    )
    worker = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )
    assert exchange(ledger, start(supervisor_identity(worker.pid))).outcome == "started"
    return worker


def _finish_recording(
    ledger: StudioJobLedger, sent: StorageFinishRequest, payloads: Sequence[FinishPayload]
) -> StorageFinishResponse:
    """Run the real authority handler with the recording ceiling and the real client."""
    service, client = socket.socketpair()
    failures: list[BaseException] = []

    def serve() -> None:
        try:
            serve_finish(
                service,
                ledger=ledger,
                workspace="default",
                expected_api_uid=os.getuid(),
                frame_max_bytes=FRAME,
                max_artifact_bytes=1024,
                max_artifact_entries=4,
                deadline=time.monotonic() + time_limit(300),
                recording_max_bytes=RECORDING_LIMIT,
            )
        except BaseException as exc:
            failures.append(exc)

    thread = threading.Thread(target=serve)
    thread.start()
    try:
        return exchange_finish(
            client,
            sent,
            payloads,
            expected_service_uid=os.getuid(),
            max_bytes=FRAME,
            deadline=time.monotonic() + time_limit(300),
        )
    finally:
        thread.join(timeout=time_limit(300))
        assert not thread.is_alive()
        assert failures == []


def _state(ledger: StudioJobLedger) -> str:
    """Return the job's durable state as the authority holds it."""
    return str(ledger.record(JOB, workspace="default").status)


def test_a_recording_above_the_general_budget_is_sealed_within_its_own_ceiling(
    ledger: StudioJobLedger,
) -> None:
    """The admitted recording ceiling, not the general artefact budget, bounds the output."""
    stop(_started_recording_job(ledger))
    payload = bytes(range(256)) * 40
    sent = request({OUTPUT: payload})
    response = _finish_recording(ledger, sent, [payload])
    assert (response.reply, response.reason) == ("sealed", None)
    assert (ledger.path.parent / JOB / OUTPUT).read_bytes() == payload
    assert _state(ledger) == "completed"


def test_a_job_that_is_not_a_recording_keeps_the_general_budget(
    ledger: StudioJobLedger,
) -> None:
    """With a recording ceiling configured, an ordinary job still finishes under the general budget."""
    stop(started(ledger))
    payload = b'{"ok": true}'
    response = _finish_recording(ledger, request({"summary.json": payload}), [payload])
    assert (response.reply, response.reason) == ("sealed", None)
    assert (ledger.path.parent / JOB / "summary.json").read_bytes() == payload
    assert _state(ledger) == "completed"


def test_recording_bytes_unlike_their_digest_are_refused_and_nothing_is_kept(
    ledger: StudioJobLedger,
) -> None:
    """Streamed bytes whose digest differs from the declaration are refused as ``bytes``."""
    stop(_started_recording_job(ledger))
    declared = bytes(range(256)) * 8
    damaged = bytes(reversed(declared))
    sent = request({OUTPUT: declared})
    response = _finish_recording(ledger, sent, [damaged])
    assert (response.reply, response.reason) == ("refused", "bytes")
    assert not (ledger.path.parent / JOB / OUTPUT).exists()
    assert _state(ledger) == "running"


def test_a_different_artefact_holding_the_path_is_refused_and_kept(
    ledger: StudioJobLedger,
) -> None:
    """A path already holding other bytes is a ``conflict``; those bytes stay as they were."""
    stop(_started_recording_job(ledger))
    sealed = ledger.path.parent / JOB / OUTPUT
    sealed.parent.mkdir(mode=0o700, exist_ok=True)
    sealed.write_bytes(b"earlier sealed recording")
    payload = bytes(range(256)) * 8
    response = _finish_recording(ledger, request({OUTPUT: payload}), [payload])
    assert (response.reply, response.reason) == ("refused", "conflict")
    assert sealed.read_bytes() == b"earlier sealed recording"
    assert _state(ledger) == "running"


def test_a_finish_for_a_job_the_authority_does_not_hold_reads_no_ceiling(
    ledger: StudioJobLedger,
) -> None:
    """An unknown job is refused without reading a recording ceiling or sealing anything."""
    payload = b"\x00" * 16
    response = _finish_recording(ledger, request({OUTPUT: payload}), [payload])
    assert response.reply == "refused"
    assert not (ledger.path.parent / JOB).exists()


def test_a_spooled_recording_is_sent_from_its_verified_copy_and_sealed(
    ledger: StudioJobLedger, tmp_path: Path
) -> None:
    """The worker's spool is read into a verified private copy and sealed byte for byte.

    The recording is larger than one frame, so the copy is sent as several
    frames. The client must rewind the caller's stream even after a previous
    read. The caller keeps it open for retries and closes it after the exchange.
    """
    stop(_started_recording_job(ledger))
    payload = bytes(range(256)) * 40
    spool = tmp_path / "spool"
    spool.mkdir()
    (spool / OUTPUT).write_bytes(payload)
    manifest = [
        {
            "relative_path": OUTPUT,
            "size_bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    ]
    (spool / RESULT_NAME).write_text(json.dumps({"status": "completed", "artifacts": manifest}))
    directory = os.open(spool, os.O_RDONLY | os.O_DIRECTORY)
    try:
        sent, payloads = spool_finish_request(
            directory,
            workspace="default",
            job_id=JOB,
            outcome=None,
            exit_status=0,
            frame_max_bytes=FRAME,
            max_artifact_bytes=RECORDING_LIMIT,
            max_artifact_entries=4,
            stream_recording=True,
        )
    finally:
        os.close(directory)
    (recording,) = payloads
    assert isinstance(recording, RecordingArtifact)
    with recording.stream as snapshot:
        (spool / OUTPUT).write_bytes(b"\x00" * len(payload))
        assert len(payload) > FRAME
        assert snapshot.read() == payload
        response = _finish_recording(ledger, sent, payloads)
        assert not snapshot.closed
    assert snapshot.closed
    assert (response.reply, response.reason) == ("sealed", None)
    assert (ledger.path.parent / JOB / OUTPUT).read_bytes() == payload
    assert _state(ledger) == "completed"
