# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio event recording workflow

"""Process original event recordings using the installed Spike Format Bridge library."""

from abc import abstractmethod
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final, Protocol, cast

from sc_neurocore.studio.platform.jobs_context import StudioJobContext
from sc_neurocore.studio.platform.jobs_models import StudioJobRefused
from sc_neurocore.studio.platform.jobs_worker_refusals import (
    AEDAT2_IMPORT_REFUSED,
    AEDAT2_UNAVAILABLE,
    AEDAT4_IMPORT_REFUSED,
    AEDAT4_UNAVAILABLE,
    AEDAT31_IMPORT_REFUSED,
    AEDAT31_UNAVAILABLE,
    NMNIST_IMPORT_REFUSED,
    NMNIST_UNAVAILABLE,
    NWB_IMPORT_REFUSED,
    NWB_UNAVAILABLE,
    PROPHESEE_HDF5_IMPORT_REFUSED,
    PROPHESEE_HDF5_UNAVAILABLE,
    PROPHESEE_RAW_IMPORT_REFUSED,
    PROPHESEE_RAW_UNAVAILABLE,
    TABULAR_DVS_IMPORT_REFUSED,
    TABULAR_DVS_UNAVAILABLE,
)
from sc_neurocore.studio.platform.recording_archive import archive_recording
from sc_neurocore.studio.platform.storage_spike_log_worker_configuration import (
    authority_from_environment,
    stage_spike_log_evidence,
)
from sc_neurocore.studio.recording_request import (
    RECORDING_IMPORT_ARTIFACTS,
    EventRecordingKind,
    RecordingRequest,
)


class _Preview(Protocol):
    @abstractmethod
    def __call__(
        self,
        source: Path,
        *,
        digest: str,
        maximum_bytes: int,
        checkpoint: Callable[[], None],
    ) -> dict[str, object]:
        """Summarise a source recording without converting it."""


class _Import(Protocol):
    @abstractmethod
    def __call__(
        self,
        source: Path,
        *,
        digest: str,
        authority: Path,
        output: Path,
        maximum_bytes: int,
        checkpoint: Callable[[], None],
    ) -> dict[str, object]:
        """Convert a source recording into the native and conversion outputs."""


@dataclass(frozen=True, slots=True)
class _Bridge:
    preview: _Preview | _Import
    convert: _Import
    preview_requires_selection: bool = False


EVENT_RECORDING_UNAVAILABLE: Final[Mapping[EventRecordingKind, str]] = {
    "nwb": NWB_UNAVAILABLE,
    "aedat2": AEDAT2_UNAVAILABLE,
    "aedat31": AEDAT31_UNAVAILABLE,
    "tabular_dvs": TABULAR_DVS_UNAVAILABLE,
    "aedat4": AEDAT4_UNAVAILABLE,
    "nmnist": NMNIST_UNAVAILABLE,
    "prophesee_raw": PROPHESEE_RAW_UNAVAILABLE,
    "prophesee_hdf5": PROPHESEE_HDF5_UNAVAILABLE,
}
_IMPORT_REFUSED = {
    "nwb": NWB_IMPORT_REFUSED,
    "aedat2": AEDAT2_IMPORT_REFUSED,
    "aedat31": AEDAT31_IMPORT_REFUSED,
    "tabular_dvs": TABULAR_DVS_IMPORT_REFUSED,
    "aedat4": AEDAT4_IMPORT_REFUSED,
    "nmnist": NMNIST_IMPORT_REFUSED,
    "prophesee_raw": PROPHESEE_RAW_IMPORT_REFUSED,
    "prophesee_hdf5": PROPHESEE_HDF5_IMPORT_REFUSED,
}


@lru_cache(maxsize=len(EVENT_RECORDING_UNAVAILABLE))
def _bridge(kind: EventRecordingKind) -> _Bridge | None:
    try:
        module = import_module(f"spike_format_bridge.{kind}_ingestion")
    except (ImportError, OSError):
        return None
    selected_preview = kind in (
        "aedat2",
        "aedat31",
        "tabular_dvs",
        "nmnist",
        "prophesee_raw",
        "prophesee_hdf5",
    )
    if kind in ("nwb", "prophesee_hdf5"):
        probe = getattr(module, f"{kind}_ingestion_available", None)
        if not callable(probe) or not probe():
            return None
    if kind == "nwb":
        names = ("preview_nwb_units", "import_nwb_units")
    elif selected_preview:
        names = ("preview_selected_recording", "import_recording")
    else:
        names = ("preview_recording", "import_recording")
    preview, convert = (getattr(module, name, None) for name in names)
    if not callable(preview) or not callable(convert):
        return None
    return _Bridge(cast(_Preview | _Import, preview), cast(_Import, convert), selected_preview)


def event_recording_available(kind: EventRecordingKind) -> bool:
    """Report whether this installation has the reader and importer."""
    return _bridge(kind) is not None


def run_event_recording(
    context: StudioJobContext,
    source: Path,
    request: RecordingRequest,
    kind: EventRecordingKind,
    maximum: int,
) -> dict[str, object]:
    """Return a pinned preview or a verified downloadable import bundle."""
    bridge = _bridge(kind)
    if bridge is None:
        raise StudioJobRefused(EVENT_RECORDING_UNAVAILABLE[kind])
    result: dict[str, object] = {"source_kind": kind}
    digest = "sha256:" + request.source.sha256
    artifact_name = RECORDING_IMPORT_ARTIFACTS[kind]
    try:
        previewing = request.action == "inspect"
        if previewing and not bridge.preview_requires_selection:
            result[kind] = cast(_Preview, bridge.preview)(
                source, digest=digest, maximum_bytes=maximum, checkpoint=context.check_cancelled
            )
            return result
        destination = context.recording_output_path(artifact_name)
        with TemporaryDirectory(
            prefix="event-import-", dir=context.scratch_directory()
        ) as directory:
            work = Path(directory)
            authority = authority_from_environment(os.environ)
            with stage_spike_log_evidence(
                authority, raw_sha256=request.source.sha256, scratch=work
            ) as selected:
                process = cast(_Import, bridge.preview) if previewing else bridge.convert
                result[kind] = process(
                    source,
                    digest=digest,
                    authority=selected,
                    output=work,
                    maximum_bytes=maximum,
                    checkpoint=context.check_cancelled,
                )
            if previewing:
                return result
            archive = work / artifact_name
            archive_recording(
                work,
                archive,
                maximum,
                context.check_cancelled,
                roots=("native", "conversion"),
                compressed=kind
                in ("aedat2", "aedat31", "tabular_dvs", "prophesee_raw", "prophesee_hdf5"),
            )
            context.check_cancelled()
            archive.replace(destination)
    except (KeyError, ValueError, OSError) as error:
        raise StudioJobRefused(_IMPORT_REFUSED[kind]) from error
    artifact = context.publish_recording_output(artifact_name, max_bytes=maximum)
    result.update(
        verified=True, artifact_bytes=artifact.size_bytes, artifact_sha256=artifact.sha256
    )
    return result
