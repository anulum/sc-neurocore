# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Isolated recording downloads

"""Verify streamed recording outputs against the immutable job receipt."""

from __future__ import annotations

import time

from pydantic import TypeAdapter

from sc_neurocore.studio.platform.jobs_models import StudioJobArtifact
from sc_neurocore.studio.platform.recording_artifact import (
    RecordingArtifact,
    spool_verified_recording,
)
from sc_neurocore.studio.platform.storage_artifact_chunks import stream_artifact_chunks
from sc_neurocore.studio.platform.storage_artifact_client import artifact_request
from sc_neurocore.studio.platform.storage_artifact_protocol import (
    ArtifactRoute,
    decode_artifact_response,
    encode_artifact_message,
)
from sc_neurocore.studio.platform.storage_generation_exchanges import GenerationRuntime
from sc_neurocore.studio.platform.storage_peer import read_verified_frame, write_verified_frame
from sc_neurocore.studio.platform.storage_record_protocol import StorageRequester
from sc_neurocore.studio.recording_request import RECORDING_ARTIFACT_ROUTE

_ROUTE: TypeAdapter[ArtifactRoute] = TypeAdapter(ArtifactRoute)


def download_recording_from_storage(
    runtime: GenerationRuntime,
    job_id: str,
    artifact: StudioJobArtifact,
    requester: StorageRequester,
) -> RecordingArtifact:
    """Copy a bounded verified stream into a private response snapshot."""
    route = _ROUTE.validate_python(RECORDING_ARTIFACT_ROUTE)
    request = artifact_request(
        runtime.workspace,
        job_id,
        artifact.relative_path,
        requester=requester,
        route=route,
    )
    deadline = time.monotonic() + runtime.transfer_timeout_seconds
    with runtime.connect() as channel:
        write_verified_frame(
            channel,
            encode_artifact_message(request),
            expected_uid=runtime.storage_uid,
            max_bytes=runtime.frame_max_bytes,
            deadline=deadline,
        )
        reply = read_verified_frame(
            channel,
            expected_uid=runtime.storage_uid,
            max_bytes=runtime.frame_max_bytes,
            deadline=deadline,
        )
        declaration = decode_artifact_response(
            reply, request=request, max_bytes=runtime.frame_max_bytes
        ).artifact
        if (
            declaration is None
            or declaration.size_bytes != artifact.size_bytes
            or declaration.sha256 != artifact.sha256
        ):
            raise ValueError("storage recording declaration does not match the verified receipt")
        return spool_verified_recording(
            artifact,
            stream_artifact_chunks(
                channel,
                declaration,
                expected_service_uid=runtime.storage_uid,
                frame_max_bytes=runtime.frame_max_bytes,
                max_artifact_bytes=artifact.size_bytes,
                deadline=deadline,
            ),
            max_bytes=artifact.size_bytes,
        )
