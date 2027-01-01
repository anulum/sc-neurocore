# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Recording codec operations

"""Encode, verify and export recordings through the shared file adapters."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

from sc_neurocore.spike_codec import describe_codec
from sc_neurocore.spike_codec.recording_refusals import RecordingRefusal, refused_as

from .file import (
    MAX_FRAME_VALUES,
    _LENGTH,
    CodecFileHeader,
    atomic_codec_output,
    iter_codec_packets,
    read_codec_header,
    write_codec_file,
)

if TYPE_CHECKING:
    from .samples import OutputField, SampleInput, Samples

Progress = Callable[[int, int], None]
Preview = Callable[[int, Mapping[str, "Samples"]], None]


@dataclass(frozen=True, slots=True)
class RecordingOptions:
    """Select a codec and describe acquisition geometry.

    Attributes
    ----------
    codec : str
        Catalogue name.
    variant : str | None, default=None
        Named variant or the default for this codec.
    frame_rows : int | None, default=None
        Maximum number of source rows per packet. The default is bounded by
        the source channel count.
    sample_rate_hz : int | None, default=None
        Acquisition rate in Hz. A WAV header supplies its own rate.
    rows : int | None, default=None
        Declared time steps for sorted event CSV or legacy BCI RLE.
    channels : int | None, default=None
        Declared channel count for sorted event CSV or legacy BCI RLE.
    codec_options : Mapping[str, str | int], default=field(default_factory=dict)
        Settings to store in the packet file and validate against the codec.
    legacy_rle : bool, default=False
        Interpret the source as explicitly selected legacy BCI raster data.
    """

    codec: str
    variant: str | None = None
    frame_rows: int | None = None
    sample_rate_hz: int | None = None
    rows: int | None = None
    channels: int | None = None
    codec_options: Mapping[str, str | int] = field(default_factory=dict)
    legacy_rle: bool = False


@dataclass(frozen=True, slots=True)
class EncodedRecording:
    """Describe a published recording, including its framed byte count and digest."""

    header: CodecFileHeader
    backend: str
    native_scope: str
    size_bytes: int
    content_sha256: str


@dataclass(frozen=True, slots=True)
class DecodedRecording:
    """Describe verified fields returned by the decoder or written to an export."""

    header: CodecFileHeader
    backend: str
    native_scope: str
    fields: tuple[OutputField, ...]


def recording_header(
    path: Path, samples: SampleInput, options: RecordingOptions
) -> CodecFileHeader:
    """Combine the source shape and codec options into bounded recording metadata."""
    with refused_as("codec_unknown"):
        descriptor = describe_codec(options.codec)
        variant = descriptor.variant(options.variant).name
    if options.legacy_rle and descriptor.input_kind != "binary_raster":
        raise RecordingRefusal(
            "raster_codec_only", "legacy RLE can only be encoded by a raster codec"
        )
    if path.suffix.lower() == ".csv" and descriptor.input_kind != "binary_raster":
        raise RecordingRefusal(
            "raster_codec_only", "event CSV can only be encoded by a raster codec"
        )
    frame_rows = options.frame_rows
    if frame_rows is None:
        frame_rows = min(4096, MAX_FRAME_VALUES // max(samples.channels, 1))
    return CodecFileHeader(
        descriptor.name,
        variant,
        samples.rows,
        samples.channels,
        frame_rows,
        samples.sample_rate_hz,
        dict(options.codec_options),
    )


def open_recording_source(
    path: Path, options: RecordingOptions
) -> AbstractContextManager[SampleInput]:
    """Open the declared recording format with its own geometry rules."""
    if options.legacy_rle:
        from .legacy_rle import open_legacy_raster

        return open_legacy_raster(path, options.rows, options.channels, options.sample_rate_hz)
    from .samples import open_sample_input

    return open_sample_input(
        path,
        options.sample_rate_hz,
        event_rows=options.rows,
        event_channels=options.channels,
    )


def encode_recording(
    source: Path,
    destination: Path,
    options: RecordingOptions,
    *,
    backend: str = "auto",
    overwrite: bool = False,
    progress: Progress | None = None,
    max_output_bytes: int | None = None,
) -> EncodedRecording:
    """Encode bounded source windows and publish the complete packet file.

    Parameters
    ----------
    source : Path
        Input acquisition on the local filesystem.
    destination : Path
        Output packet file distinct from the input.
    options : RecordingOptions
        Codec, variant and source geometry.
    backend : str, default="auto"
        Runtime backend selector supported by the selected codec and direction.
    overwrite : bool, default=False
        Permit atomic replacement of an existing destination after success.
    progress : Progress | None, default=None
        Optional callback with processed and total input rows, called after
        each window is encoded. Raising abandons the pending destination.
    max_output_bytes : int | None, default=None
        Optional positive limit on the complete encoded file in bytes,
        including frame lengths, header and digest. Equality is allowed.

    Returns
    -------
    EncodedRecording
        Metadata and content digest of the published file.
    """
    with open_recording_source(source, options) as samples:
        header = recording_header(source, samples, options)
        return encode_recording_windows(
            destination,
            header,
            samples.windows(header.frame_sizes()),
            source=source,
            backend=backend,
            overwrite=overwrite,
            progress=progress,
            max_output_bytes=max_output_bytes,
        )


def encode_recording_windows(
    destination: Path,
    header: CodecFileHeader,
    windows: Iterable[Samples],
    *,
    source: Path | None = None,
    backend: str = "auto",
    overwrite: bool = False,
    progress: Progress | None = None,
    max_output_bytes: int | None = None,
) -> EncodedRecording:
    """Encode a sequence of bounded sample windows as one recording.

    Parameters
    ----------
    destination : Path
        File in which to publish the complete recording.
    header : CodecFileHeader
        Codec and expected geometry, including the final window size.
    windows : Iterable[Samples]
        Consecutive sample windows in the exact order and sizes declared by
        the header. A shape or count mismatch aborts publication. Masked
        samples are invalid because the file cannot mark missing observations.
    source : Path | None, default=None
        Optional on-disk input, for refusing input/output aliasing.
    backend : str, default="auto"
        Backend selector forwarded to the declared codec.
    overwrite : bool, default=False
        Replace an existing destination atomically after successful encoding.
    progress : Progress | None, default=None
        Optional callback called after encoding each window. Raising leaves
        the previous destination intact.
    max_output_bytes : int | None, default=None
        Optional positive bound on the completed file size.

    Returns
    -------
    EncodedRecording
        Published framing metadata, digest and effective backend.

    Raises
    ------
    RecordingRefusal
        The dimensions or a window violate the file contract.
    ValueError
        The codec options violate it.
    """
    import numpy as np

    from .routes import make_file_encoder

    if max_output_bytes is not None and (
        type(max_output_bytes) is not int or max_output_bytes <= 0
    ):
        raise ValueError("recording output limit must be a positive integer")
    packet_overhead = _LENGTH.size + hashlib.sha256().digest_size
    # Caller-owned options can change during iteration or in a progress callback.
    header = replace(header, options=dict(header.options))
    encoder = make_file_encoder(header, backend)

    def packets() -> Iterator[bytes]:
        processed = 0
        for rows, window in zip(header.frame_sizes(), windows, strict=True):
            if window.shape != (rows, header.channels):
                raise ValueError("recording window does not match the declared geometry")
            with refused_as("codec_samples"):
                if np.ma.is_masked(window):
                    raise ValueError("recording window contains masked samples")
                packet = encoder.encode(window)
            if (
                max_output_bytes is not None
                and stream.tell() + len(packet) + packet_overhead > max_output_bytes
            ):
                raise RecordingRefusal(
                    "output_limit", "encoded recording exceeds its configured size limit"
                )
            processed += rows
            if progress is not None:
                progress(processed, header.rows)
            yield packet

    with (
        atomic_codec_output(destination, source, overwrite) as pending,
        pending.open("xb") as stream,
    ):
        digest = write_codec_file(stream, header, packets())
        size = stream.tell()
        if max_output_bytes is not None and size > max_output_bytes:
            raise RecordingRefusal(
                "output_limit", "encoded recording exceeds its configured size limit"
            )
    return EncodedRecording(header, encoder.backend, encoder.native_scope, size, digest)


def _export_fields(
    fields: tuple[OutputField, ...], field_name: str, suffix: str
) -> tuple[OutputField, ...]:
    """Select the arrays to publish after checking the full decoded layout."""
    if field_name != "all":
        fields = tuple(field for field in fields if field.name == field_name)
        if not fields:
            raise ValueError(f"decoded file has no {field_name!r} field")
    if suffix not in (".npy", ".npz") or (suffix == ".npy" and len(fields) != 1):
        raise ValueError("use .npz for multiple fields or select one field for .npy output")
    return fields


def decode_recording(
    source: Path,
    destination: Path | None = None,
    *,
    backend: str = "auto",
    field_name: str = "all",
    overwrite: bool = False,
    progress: Progress | None = None,
    preview: Preview | None = None,
    max_decoded_bytes: int | None = None,
) -> DecodedRecording:
    """Verify every packet and optionally export decoded fields atomically.

    Parameters
    ----------
    source : Path
        Framed packet file to verify.
    destination : Path | None, default=None
        Optional NPY or NPZ output. Omit it to verify without exporting.
        An unavailable field or incompatible export format raises ``ValueError``.
    backend : str, default="auto"
        Runtime backend selector for decoding.
    field_name : str, default="all"
        Exported field or "all" for every available field.
    overwrite : bool, default=False
        Permit atomic replacement of an existing destination after success.
    progress : Progress | None, default=None
        Optional callback with processed and total input rows.
    preview : Preview | None, default=None
        Optional callback with the input row offset and read-only views of
        the decoded fields. Collect only the preview needed. The file is
        unverified until this function returns. Raising in either callback
        abandons the export.
    max_decoded_bytes : int | None, default=None
        Optional positive limit on the combined bytes of all decoded arrays.
        Verification and single-field exports count every field. Archive
        headers, temporary storage and decoder working memory are separate.
        An invalid limit raises ``ValueError``. If the arrays exceed the limit,
        the reader raises ``RecordingRefusal`` with reason ``decoded_limit``
        before the first packet, callback or pending export.

    Returns
    -------
    DecodedRecording
        Verified recording metadata and the selected fields.
    """
    from .routes import make_file_decoder
    from .samples import write_decoded_samples

    with source.open("rb") as stream:
        header, prefix = read_codec_header(stream)
        decoder = make_file_decoder(header, backend, max_decoded_bytes=max_decoded_bytes)
        fields = decoder.fields

        def decode_window(start: int, rows: int, packet: bytes) -> dict[str, Samples]:
            """Keep preview references local to a single decoded window."""
            with refused_as("codec_file_damaged"):
                values = decoder.decode(packet, rows)
            if preview is not None:
                views = {name: data.view() for name, data in values.items()}
                for view in views.values():
                    view.setflags(write=False)
                preview(start, views)
            if progress is not None:
                progress(start + rows, header.rows)
            return values

        def windows() -> Iterator[dict[str, Samples]]:
            """Release each packet before requesting another from the stream."""
            processed = 0
            for rows, packet in iter_codec_packets(stream, header, prefix):
                yield decode_window(processed, rows, packet)
                del packet
                processed += rows

        if destination is None:
            for frame in windows():
                del frame  # Do not pin decoded arrays while reading the next frame.
        else:
            suffix = destination.suffix.lower()
            fields = _export_fields(fields, field_name, suffix)
            with atomic_codec_output(destination, source, overwrite) as pending:
                write_decoded_samples(pending, fields, windows(), archive=suffix == ".npz")
    return DecodedRecording(header, decoder.backend, decoder.native_scope, fields)
