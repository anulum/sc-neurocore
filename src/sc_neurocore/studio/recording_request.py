# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio recording job request

"""Validate recording options both before admission and in the worker."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Final, Literal, Self, TypeGuard

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sc_neurocore.studio.platform.recording_limits import RecordingKind
from sc_neurocore.studio.platform.recording_upload_state import RecordingDeclaration

if TYPE_CHECKING:
    from sc_neurocore.cli.codec.recording import RecordingOptions


RecordingAction = Literal["inspect", "encode", "verify", "export", "import"]
RecordingBackend = Literal["auto", "python", "rust", "gpu"]
RECORDING_NAMED_TASK = "recording.run"
RECORDING_TASK_PATH = "sc_neurocore.studio.recording_job:run_recording_job"
RECORDING_SUBMIT_ROUTE = "/api/recordings/jobs"
RECORDING_ARTIFACT_ROUTE: Final = "/api/recordings/jobs/{job_id}/artifact"
RECORDING_CODEC_ARTIFACT = "recording.sc-codec"
RECORDING_EXPORT_ARTIFACT = "recording.npz"
EventRecordingKind = Literal[
    "nwb", "aedat4", "nmnist", "prophesee_raw", "prophesee_hdf5", "aedat2", "aedat31", "tabular_dvs"
]
RECORDING_IMPORT_ARTIFACTS: Final[dict[EventRecordingKind, str]] = {
    "nwb": "recording.nwb-import.zip",
    "aedat2": "recording.aedat2-import.zip",
    "aedat31": "recording.aedat31-import.zip",
    "tabular_dvs": "recording.dvs-table-import.zip",
    "aedat4": "recording.aedat4-import.zip",
    "nmnist": "recording.nmnist-import.zip",
    "prophesee_raw": "recording.prophesee-raw-import.zip",
    "prophesee_hdf5": "recording.prophesee-hdf5-import.zip",
}


def is_event_recording_kind(value: object) -> TypeGuard[EventRecordingKind]:
    """Identify the recording formats that publish a verified event import."""
    return isinstance(value, str) and value in RECORDING_IMPORT_ARTIFACTS


class SourceDeclaration(BaseModel):
    """Length, digest and format supplied by the operator."""

    model_config = ConfigDict(extra="forbid", strict=True)

    kind: RecordingKind
    size: Annotated[int, Field(gt=0)]
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]

    def recording(self) -> RecordingDeclaration:
        """Translate the HTTP payload into the storage authority declaration."""
        return RecordingDeclaration(self.kind, self.size, self.sha256)


class RecordingRequest(BaseModel):
    """Select a sealed source and the work to run in a supervised process."""

    model_config = ConfigDict(extra="forbid", strict=True)

    upload_id: Annotated[str, Field(pattern=r"^[0-9a-f]{48}$")]
    source: SourceDeclaration
    action: RecordingAction
    backend: RecordingBackend = "auto"
    codec: Annotated[str, Field(min_length=1, max_length=64)] | None = None
    variant: Annotated[str, Field(min_length=1, max_length=64)] | None = None
    frame_rows: Annotated[int, Field(gt=0)] | None = None
    sample_rate_hz: Annotated[int, Field(gt=0)] | None = None
    rows: Annotated[int, Field(gt=0)] | None = None
    channels: Annotated[int, Field(gt=0)] | None = None
    codec_options: Annotated[dict[str, str | int], Field(max_length=16)] = Field(
        default_factory=dict
    )

    @model_validator(mode="after")
    def check_operation(self) -> Self:
        """Enforce format-specific operations before allocation."""
        if self.source.kind == "slog" and (
            self.action != "inspect"
            or self.backend != "auto"
            or any(
                value is not None
                for value in (
                    self.codec,
                    self.variant,
                    self.frame_rows,
                    self.sample_rate_hz,
                    self.rows,
                    self.channels,
                )
            )
            or self.codec_options
        ):
            raise ValueError("Spike Log accepts wire inspection without sample or codec options")
        if is_event_recording_kind(self.source.kind):
            if self.action not in ("inspect", "import") or self.backend not in ("auto", "python"):
                raise ValueError(
                    "Event recordings accept inspection and approved import with the Python backend"
                )
            if (
                any(
                    value is not None
                    for value in (
                        self.codec,
                        self.variant,
                        self.rows,
                        self.channels,
                        self.frame_rows,
                        self.sample_rate_hz,
                    )
                )
                or self.codec_options
            ):
                raise ValueError("Event recordings use the source events and their recorded clock")
        elif self.action == "import":
            raise ValueError("recording import requires a supported event recording")
        if self.action == "encode" and (self.source.kind == "sc-codec" or self.codec is None):
            raise ValueError("encode requires a source recording and a codec")
        if self.action in {"verify", "export"} and self.source.kind != "sc-codec":
            raise ValueError("verify and export require a saved codec file")
        if self.backend == "gpu" and self.action != "encode":
            raise ValueError("GPU selection is only supported for encoding")
        if self.source.kind in {"csv", "legacy-rle"} and (
            self.rows is None or self.channels is None
        ):
            raise ValueError("CSV and legacy RLE require rows and channels")
        return self

    def options(self) -> RecordingOptions:
        """Build the same recording options used by the installed CLI."""
        from sc_neurocore.cli.codec.recording import RecordingOptions

        return RecordingOptions(
            codec=self.codec or "",
            variant=self.variant,
            frame_rows=self.frame_rows,
            sample_rate_hz=self.sample_rate_hz,
            rows=self.rows,
            channels=self.channels,
            codec_options=self.codec_options,
            legacy_rle=self.source.kind == "legacy-rle",
        )


class RecordingTask(BaseModel):
    """Bind operator-selected work to the authority's own recording limit."""

    model_config = ConfigDict(extra="forbid", strict=True)

    request: RecordingRequest
    max_bytes: Annotated[int, Field(gt=0, le=1 << 30)]
