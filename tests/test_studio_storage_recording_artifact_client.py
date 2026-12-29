# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the recording download from the storage authority

"""A recording is downloaded only when the storage peer declares what the job receipt declared."""

from __future__ import annotations

import hashlib
import os
import socket
import time
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest

from sc_neurocore.studio.platform.jobs_models import StudioJobArtifact
from sc_neurocore.studio.platform.storage_artifact_protocol import (
    StorageArtifactResponse,
    decode_artifact_request,
    encode_artifact_message,
)
from sc_neurocore.studio.platform.storage_finish_protocol import FinishArtifact
from sc_neurocore.studio.platform.storage_generation_exchanges import GenerationRuntime
from sc_neurocore.studio.platform.storage_live_spool import LiveSpools
from sc_neurocore.studio.platform.storage_peer import read_verified_frame, write_verified_frame
from sc_neurocore.studio.platform.storage_record_protocol import StorageRequester
from sc_neurocore.studio.platform.storage_recording_artifact_client import (
    download_recording_from_storage,
)
from tools.host_limits import time_limit

FRAME = 4096
JOB = "sj_" + "7" * 16
NAME = "recording.bin"
CONTENT = b"recorded events" * 400


@contextmanager
def _authority(
    base: Path, size: int, digest: str
) -> Iterator[tuple[GenerationRuntime, Future[None]]]:
    """Yield a runtime connected to a peer that declares ``size`` and ``digest`` for the recording.

    The peer is the far end of a real Unix socket pair. It reads the client's
    request, answers with the declaration and streams ``CONTENT`` in frames.
    """
    near, far = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    uid = os.getuid()

    def serve() -> None:
        """Answer one artefact request; a client that hangs up ends the stream."""
        deadline = time.monotonic() + time_limit(300)
        with far:
            request = decode_artifact_request(
                read_verified_frame(far, expected_uid=uid, max_bytes=FRAME, deadline=deadline),
                max_bytes=FRAME,
            )
            assert (request.workspace, request.job_id, request.relative_path) == (
                "default",
                JOB,
                NAME,
            )
            reply = StorageArtifactResponse(
                schema_version="studio.storage.artifact.v2",
                operation="artifact",
                request_id=request.request_id,
                status="ok",
                artifact=FinishArtifact(relative_path=NAME, size_bytes=size, sha256=digest),
            )
            frames = [encode_artifact_message(reply)]
            frames += [CONTENT[at : at + FRAME] for at in range(0, len(CONTENT), FRAME)]
            for frame in frames:
                write_verified_frame(
                    far, frame, expected_uid=uid, max_bytes=FRAME, deadline=deadline
                )

    runtime = GenerationRuntime(
        workspace="default",
        spool_root=base / "spool",
        storage_uid=uid,
        frame_max_bytes=FRAME,
        transfer_timeout_seconds=time_limit(300),
        launcher_socket=base / "launcher.sock",
        launcher_uid=uid,
        worker_uid=uid,
        worker_gid=os.getgid(),
        max_artifact_bytes=1 << 20,
        artifact_total_bytes=1 << 20,
        artifact_entries=4,
        grant_timeout_seconds=time_limit(300),
        heartbeat_seconds=0.2,
        poll_seconds=0.05,
        attempts=1,
        connect=lambda: near,
        live=LiveSpools(retain=0, max_seed_bytes=1),
    )
    with near, ThreadPoolExecutor(max_workers=1) as pool:
        yield runtime, pool.submit(serve)


def _receipt() -> StudioJobArtifact:
    """Return the artefact entry of the job's own verified receipt."""
    return StudioJobArtifact(NAME, len(CONTENT), hashlib.sha256(CONTENT).hexdigest())


def test_a_recording_that_matches_its_receipt_is_downloaded_whole(tmp_path: Path) -> None:
    """The declared size and digest agree with the receipt, so the exact bytes are returned."""
    receipt = _receipt()
    with _authority(tmp_path, receipt.size_bytes, receipt.sha256) as (runtime, served):
        download = download_recording_from_storage(
            runtime, JOB, receipt, StorageRequester(principal_id="operator", roles=("studio.user",))
        )
        served.result(timeout=time_limit(300))
    assert download.artifact == receipt
    assert b"".join(download.chunks()) == CONTENT


@pytest.mark.parametrize(
    ("extra", "digest"),
    [(1, None), (0, "0" * 64)],
    ids=["size", "digest"],
)
def test_a_declaration_other_than_the_receipt_is_refused(
    tmp_path: Path, extra: int, digest: str | None
) -> None:
    """An authority that declares another size or digest for the recording is not believed."""
    receipt = _receipt()
    with (
        _authority(tmp_path, receipt.size_bytes + extra, digest or receipt.sha256) as (runtime, _),
        pytest.raises(ValueError, match="does not match the verified receipt"),
    ):
        download_recording_from_storage(
            runtime, JOB, receipt, StorageRequester(principal_id="operator", roles=("studio.user",))
        )
