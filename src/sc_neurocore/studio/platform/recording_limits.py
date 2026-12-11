# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio recording resource limits

"""Keep recording limits independent of the general Studio job limits."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Literal, get_args

RecordingKind = Literal[
    "npy",
    "wav",
    "csv",
    "legacy-rle",
    "sc-codec",
    "slog",
    "nwb",
    "aedat2",
    "aedat31",
    "tabular_dvs",
    "aedat4",
    "nmnist",
    "prophesee_raw",
    "prophesee_hdf5",
]

RECORDING_KINDS: Final = frozenset(get_args(RecordingKind))
RECORDING_SUFFIX: Final[dict[RecordingKind, str]] = {
    "npy": ".npy",
    "wav": ".wav",
    "csv": ".csv",
    "legacy-rle": ".rle",
    "sc-codec": ".sc-codec",
    "slog": ".slog",
    "nwb": ".nwb",
    "aedat2": ".aedat",
    "aedat31": ".aedat",
    "tabular_dvs": ".dvs-table",
    "aedat4": ".aedat4",
    "nmnist": ".bin",
    "prophesee_raw": ".raw",
    "prophesee_hdf5": ".hdf5",
}
RECORDING_CHUNK_BYTES: Final = 256 * 1024
DEFAULT_RECORDING_MAX_BYTES: Final = 256 * 1024 * 1024
MAX_RECORDING_BYTES: Final = 1 << 30


@dataclass(frozen=True, slots=True)
class RecordingLimits:
    """Separate byte, entry and lifetime limits for one recording authority."""

    max_bytes: int = DEFAULT_RECORDING_MAX_BYTES
    actor_quota_bytes: int = 2 * DEFAULT_RECORDING_MAX_BYTES
    total_quota_bytes: int = 8 * DEFAULT_RECORDING_MAX_BYTES
    actor_uploads: int = 4
    total_uploads: int = 32
    ttl_seconds: int = 15 * 60

    def __post_init__(self) -> None:
        """Reject inconsistent limits during startup."""
        if type(self.max_bytes) is not int or not 0 < self.max_bytes <= MAX_RECORDING_BYTES:
            raise ValueError("recording byte limit must be between one byte and one GiB")
        if not self.max_bytes <= self.actor_quota_bytes <= self.total_quota_bytes:
            raise ValueError("recording byte limits must be positive and ordered")
        if not 0 < self.actor_uploads <= self.total_uploads:
            raise ValueError("recording upload limits must be positive and ordered")
        if self.ttl_seconds <= 0:
            raise ValueError("recording upload lifetime must be positive")


def recording_limits_from_environment(env: Mapping[str, str] | None = None) -> RecordingLimits:
    """Read the same recording ceiling in the API and storage processes."""
    values = os.environ if env is None else env
    raw = values.get("SC_NEUROCORE_STUDIO_RECORDING_MAX_BYTES")
    maximum = DEFAULT_RECORDING_MAX_BYTES if raw is None else int(raw)
    return RecordingLimits(
        max_bytes=maximum, actor_quota_bytes=2 * maximum, total_quota_bytes=8 * maximum
    )
