# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Supervised Studio recording operations

"""Run the installed codec implementation on an authority-owned recording seed."""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

import numpy as np

from sc_neurocore.cli.codec.file import CodecFileHeader, read_codec_header
from sc_neurocore.cli.codec.recording import (
    decode_recording,
    encode_recording,
    open_recording_source,
    recording_header,
)
from sc_neurocore.cli.codec.routes import check_file_options, decoded_fields
from sc_neurocore.cli.codec.samples import Samples
from sc_neurocore.spike_codec.recording_refusals import RecordingRefusal
from sc_neurocore.studio.event_recording import run_event_recording
from sc_neurocore.studio.platform.jobs_context import StudioJobContext
from sc_neurocore.studio.platform.jobs_models import StudioJobRefused
from sc_neurocore.studio.platform.recording_limits import RECORDING_SUFFIX
from sc_neurocore.studio.recording_refusals import (
    RECORDING_DECODED_LIMIT,
    RECORDING_REFUSED,
    RECORDING_SEED_CHANGED,
)
from sc_neurocore.studio.recording_request import (
    RECORDING_CODEC_ARTIFACT,
    RECORDING_EXPORT_ARTIFACT,
    RecordingRequest,
    RecordingTask,
    is_event_recording_kind,
)
from sc_neurocore.studio.spike_log_recording import inspect_spike_log

RECORDING_RESULT_SCHEMA = "studio.recording.result.v1"
RECORDING_PREVIEW_ROWS = 32
RECORDING_PREVIEW_CHANNELS = 8


def _check_decoded_budget(header: CodecFileHeader, max_bytes: int) -> None:
    """Validate the options and the full decoded shape before reading frames."""
    check_file_options(header)
    projected = sum(
        field.rows * field.channels * np.dtype(field.dtype).itemsize
        for field in decoded_fields(header)
    )
    if projected > max_bytes:
        raise StudioJobRefused(RECORDING_DECODED_LIMIT)


def _checked_header(source: Path, max_bytes: int) -> CodecFileHeader:
    """Read a bounded header and check its declared decoded layout."""
    with source.open("rb") as stream:
        header, _prefix = read_codec_header(stream)
    _check_decoded_budget(header, max_bytes)
    return header


def _profile(source: Path, request: RecordingRequest, max_bytes: int) -> dict[str, object]:
    """Identify recording geometry through the codec readers."""
    if request.source.kind == "sc-codec":
        header = _checked_header(source, max_bytes)
        return {"source_kind": request.source.kind, **asdict(header)}
    with open_recording_source(source, request.options()) as samples:
        return {
            "source_dtype": samples.dtype,
            "source_kind": request.source.kind,
            "rows": samples.rows,
            "channels": samples.channels,
            "sample_rate_hz": samples.sample_rate_hz,
        }


def _verify(
    context: StudioJobContext,
    source: Path,
    request: RecordingRequest,
    max_bytes: int,
    export: Path | None,
) -> dict[str, object]:
    """Return previews only after the final packet and checksum pass."""
    _checked_header(source, max_bytes)
    preview: dict[str, list[list[float | None]]] = {}
    started = time.perf_counter()

    def snapshot(_offset: int, fields: Mapping[str, Samples]) -> None:
        """Keep the first few rows in each decoded field as finite JSON."""
        # Event bins and power windows advance at different rates from input samples.
        for name, values in fields.items():
            rows = preview.setdefault(name, [])
            remaining = RECORDING_PREVIEW_ROWS - len(rows)
            if remaining > 0:
                tile = values[:remaining, :RECORDING_PREVIEW_CHANNELS].astype(float)
                rows.extend(
                    [value if math.isfinite(value) else None for value in row]
                    for row in tile.tolist()
                )

    result = decode_recording(
        source,
        export,
        backend="auto" if request.backend == "gpu" else request.backend,
        progress=lambda _rows, _total: context.check_cancelled(),
        preview=snapshot,
    )
    return {
        "verified": True,
        "codec": result.header.codec,
        "variant": result.header.variant,
        "rows": result.header.rows,
        "channels": result.header.channels,
        "sample_rate_hz": result.header.sample_rate_hz,
        "frames": sum(1 for _rows in result.header.frame_sizes()),
        "decode_backend": result.backend,
        "decode_seconds": time.perf_counter() - started,
        "fields": [asdict(field) for field in result.fields],
        "preview": preview,
    }


def run_recording_job(
    context: StudioJobContext, payload: Mapping[str, object]
) -> dict[str, object]:
    """Inspect, encode, verify or export a digest-bound recording in the real worker.

    Parameters
    ----------
    context : StudioJobContext
        Work folder, cancellation and publication of the running job.
    payload : Mapping[str, object]
        The admitted task: the request and the size limit of the authority.

    Returns
    -------
    dict[str, object]
        Public result of the action.

    Raises
    ------
    StudioJobRefused
        In fixed words, when the recording, the codec file or the chosen codec
        and options cannot be processed.
    """
    try:
        return _run(context, payload)
    except RecordingRefusal as refusal:
        raise StudioJobRefused(RECORDING_REFUSED[refusal.reason]) from refusal


def _run(context: StudioJobContext, payload: Mapping[str, object]) -> dict[str, object]:
    """Run the admitted action, leaving the refusals of the readers as they are."""
    task = RecordingTask.model_validate(dict(payload))
    request, max_bytes = task.request, task.max_bytes
    context.check_cancelled()
    seed_name = f"recording{RECORDING_SUFFIX[request.source.kind]}"
    source = context.recording_seed_path(seed_name, max_bytes=max_bytes)
    with source.open("rb") as stream:
        if (
            source.stat().st_size != request.source.size
            or hashlib.file_digest(stream, "sha256").hexdigest() != request.source.sha256
        ):
            raise StudioJobRefused(RECORDING_SEED_CHANGED)
    result: dict[str, object] = {
        "schema_version": RECORDING_RESULT_SCHEMA,
        "action": request.action,
        "source_bytes": request.source.size,
    }
    kind = request.source.kind
    if is_event_recording_kind(kind):
        result.update(run_event_recording(context, source, request, kind, max_bytes))
        return result
    if request.source.kind == "slog":
        result.update(
            source_kind="slog",
            spike_log=inspect_spike_log(
                source, scratch=context.scratch_directory(), declaration=request.source
            ),
        )
        context.check_cancelled()
        return result
    if request.action == "inspect":
        result.update(_profile(source, request, max_bytes))
        return result
    staged: Path | None = None
    if request.action == "encode":
        options = request.options()
        with open_recording_source(source, options) as samples:
            _check_decoded_budget(recording_header(source, samples, options), max_bytes)
        staged = context.scratch_directory() / RECORDING_CODEC_ARTIFACT
        started = time.perf_counter()
        encoded = encode_recording(
            source,
            staged,
            options,
            backend=request.backend,
            progress=lambda _rows, _total: context.check_cancelled(),
            max_output_bytes=max_bytes,
        )
        result.update(encode_backend=encoded.backend, encode_seconds=time.perf_counter() - started)
        source = staged
    export = None
    if request.action == "export":
        export = staged = context.scratch_directory() / RECORDING_EXPORT_ARTIFACT
    result.update(_verify(context, source, request, max_bytes, export))
    context.check_cancelled()
    if staged is not None:
        staged.replace(context.recording_output_path(staged.name))
        artifact = context.publish_recording_output(staged.name, max_bytes=max_bytes)
        result.update(artifact_bytes=artifact.size_bytes, artifact_sha256=artifact.sha256)
    return result
