# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Reasons for refusing a recording

"""Name why a recording, a saved codec file or a codec choice is refused."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

RecordingReason = Literal[
    "codec_backend",
    "codec_file_checksum",
    "codec_file_damaged",
    "codec_file_format",
    "codec_file_metadata",
    "codec_file_trailing",
    "codec_file_truncated",
    "codec_options",
    "codec_samples",
    "codec_unknown",
    "decoded_limit",
    "event_csv_header",
    "event_csv_line",
    "event_csv_order",
    "geometry_limits",
    "geometry_unused",
    "legacy_rle_geometry",
    "legacy_rle_runs",
    "npy_shape",
    "npy_trailing",
    "npy_unreadable",
    "output_limit",
    "raster_codec_only",
    "sample_rate_required",
    "wav_float",
    "wav_format",
    "wav_sample_rate",
    "wav_unreadable",
]


class RecordingRefusal(ValueError):
    """Refuse a recording for one of a closed list of reasons.

    The message is a diagnostic and may quote the parser that failed. A
    service that answers other people chooses its own words by ``reason``.

    Parameters
    ----------
    reason : RecordingReason
        What is wrong with the recording, the codec file or the choice.
    message : str
        Diagnostic for the person who runs the command.

    Attributes
    ----------
    reason : RecordingReason
        The reason given at construction.
    """

    reason: RecordingReason

    def __init__(self, reason: RecordingReason, message: str) -> None:
        super().__init__(message)
        self.reason = reason

    @property
    def fault_type(self) -> str:
        """Type name of the fault behind the refusal, ``ValueError`` without one."""
        return type(self.__cause__ or ValueError()).__name__


@contextmanager
def refused_as(reason: RecordingReason, *faults: type[Exception]) -> Iterator[None]:
    """Refuse for ``reason`` whatever a parser or a codec raises inside the block.

    Parameters
    ----------
    reason : RecordingReason
        The reason given to a fault that does not carry one yet.
    *faults : type[Exception]
        Types that count as a refusal in addition to ``ValueError``.

    Yields
    ------
    None
        The block runs once.

    Raises
    ------
    RecordingRefusal
        In place of a fault of the block, with its message and with the fault
        as its cause. A refusal raised inside keeps its own reason.
    """
    refused: tuple[type[Exception], ...] = (ValueError, *faults)
    try:
        yield
    except RecordingRefusal:
        raise
    except refused as error:
        raise RecordingRefusal(reason, str(error) or type(error).__name__) from error
