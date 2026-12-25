# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Codec file input and array output

"""Read sample windows and write decoded NumPy arrays without loading a recording."""

from __future__ import annotations

import wave
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from io import BytesIO
from math import prod
from os import fstat
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryFile
from tokenize import TokenError
from typing import IO, TextIO
from zipfile import ZIP_STORED, ZIP64_LIMIT, ZipFile

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.spike_codec._pcm import pcm16_data_size
from sc_neurocore.spike_codec.recording_refusals import RecordingRefusal, refused_as

Samples = NDArray[np.generic]
# What NumPy lets through, beside ValueError, when the header of an array file is damaged.
_NPY_HEADER_FAULTS = (OverflowError, SyntaxError, TokenError, TypeError)


@dataclass(frozen=True, slots=True)
class SampleInput:
    """Shape, sample rate and forward reader of a numeric recording.

    ``dtype`` names the stored element type where the file format has a choice of types.
    """

    rows: int
    channels: int
    sample_rate_hz: int | None
    windows: Callable[[Iterable[int]], Iterator[Samples]]
    dtype: str | None = None


def _numeric_input(path: Path) -> Samples:
    """Check the declared payload against the open file before requesting a mapping."""
    with path.open("rb") as stream:
        version = np.lib.format.read_magic(stream)
        if version not in ((1, 0), (2, 0), (3, 0)):
            raise ValueError("unsupported NPY version")
        width = 2 if version == (1, 0) else 4
        prefix = stream.read(width)
        if len(prefix) != width:
            raise ValueError("truncated NPY header length")
        size = int.from_bytes(prefix, "little")
        if size > 4096:
            raise ValueError("NPY header size exceeds 4096 bytes")
        header = stream.read(size)
        # Version 3 shares version 2 framing. Numeric descriptors use only ASCII.
        if version == (3, 0) and not header.isascii():
            raise ValueError("expected an ASCII numeric NPY header")
        reader = (
            np.lib.format.read_array_header_1_0
            if width == 2
            else np.lib.format.read_array_header_2_0
        )
        shape, fortran, dtype = reader(BytesIO(prefix + header), max_header_size=4096)
        if len(shape) not in (1, 2) or dtype.kind not in "biuf":
            raise RecordingRefusal(
                "npy_shape", "NPY input must be a one- or two-dimensional numeric array"
            )
        if any(type(n) is not int or n <= 0 for n in shape):
            raise RecordingRefusal("geometry_limits", "NPY dimensions must be positive integers")
        offset = stream.tell()
        available = fstat(stream.fileno()).st_size - offset
        expected = prod(shape) * dtype.itemsize
        if available < expected:
            raise ValueError(
                f"truncated NPY input: {available} data bytes available, {expected} declared"
            )
        if available > expected:
            raise RecordingRefusal(
                "npy_trailing", "NPY input has trailing bytes after the sample array"
            )
        return np.memmap(
            stream, dtype=dtype, mode="r", offset=offset, shape=shape, order="F" if fortran else "C"
        )


def _npy_windows(array: Samples, sizes: Iterable[int]) -> Iterator[Samples]:
    offset = 0
    for rows in sizes:
        yield array[offset : offset + rows]
        offset += rows


def _pcm_windows(reader: wave.Wave_read, sizes: Iterable[int]) -> Iterator[Samples]:
    """Read whole PCM frames and identify how many bytes arrived on truncation."""
    channels = reader.getnchannels()
    frame_bytes = channels * 2
    consumed = 0
    for rows in sizes:
        data = reader.readframes(rows)
        consumed += len(data)
        if len(data) != rows * frame_bytes:
            raise RecordingRefusal(
                "wav_unreadable",
                f"truncated PCM16 recording: {consumed} data bytes available, "
                f"{reader.getnframes() * frame_bytes} declared, {frame_bytes} bytes per frame",
            )
        yield np.frombuffer(data, dtype="<i2").reshape(rows, channels)


def _event_rows(stream: TextIO, rows: int, channels: int) -> Iterator[tuple[int, int]]:
    """Yield ordered event coordinates after the header has been consumed."""
    previous = (-1, -1)
    with refused_as("event_csv_line"):
        while line := stream.readline(64):
            if len(line) == 64 or line.count(",") != 1:
                raise ValueError("event CSV requires one sample and channel per line")
            left, right = line.split(",")
            point = int(left), int(right)
            if point <= previous or not (0 <= point[0] < rows and 0 <= point[1] < channels):
                raise RecordingRefusal(
                    "event_csv_order",
                    "event indices must be sorted, unique and inside the recording",
                )
            previous = point
            yield point


def _event_windows(
    stream: TextIO, sizes: Iterable[int], rows: int, channels: int
) -> Iterator[Samples]:
    events = _event_rows(stream, rows, channels)
    point = next(events, None)
    offset = 0
    for size in sizes:
        window = np.zeros((size, channels), dtype=np.int8)
        stop = offset + size
        while point is not None and point[0] < stop:
            window[point[0] - offset, point[1]] = 1
            point = next(events, None)
        yield window
        offset = stop


@contextmanager
def _open_pcm(path: Path, sample_rate_hz: int | None) -> Iterator[SampleInput]:
    """Validate the WAV data chunk before exposing any complete frames."""
    with path.open("rb") as stream, ExitStack() as held:
        with refused_as("wav_unreadable", wave.Error, EOFError, RuntimeError):
            reader = held.enter_context(wave.open(stream, "rb"))
        if reader.getsampwidth() != 2 or reader.getcomptype() != "NONE":
            raise RecordingRefusal(
                "wav_format", "WAV input must contain uncompressed signed 16-bit samples"
            )
        with refused_as("wav_format"):
            data_bytes = pcm16_data_size(stream)
        frame_bytes = reader.getnchannels() * 2
        if data_bytes % frame_bytes:
            raise RecordingRefusal(
                "wav_unreadable",
                f"incomplete PCM16 frame: {data_bytes} data bytes, {frame_bytes} bytes per frame",
            )
        # Inspection exposes geometry without reading a single sample. Both
        # the outer RIFF chunk and the file must contain all declared frames.
        start = stream.tell()
        stream.seek(4)
        riff_end = 8 + int.from_bytes(stream.read(4), "little")
        file_end = stream.seek(0, 2)
        stream.seek(start)
        available = min(file_end, riff_end) - start
        if available < data_bytes:
            raise RecordingRefusal(
                "wav_unreadable",
                f"truncated PCM16 recording: {available} data bytes available, "
                f"{data_bytes} declared, {frame_bytes} bytes per frame",
            )
        rate = reader.getframerate()
        if sample_rate_hz is not None and type(sample_rate_hz) is not int:
            raise ValueError("invalid codec file metadata types")
        if sample_rate_hz is not None and rate != sample_rate_hz:
            raise RecordingRefusal(
                "wav_sample_rate", "specified sample rate disagrees with the WAV header"
            )
        yield SampleInput(
            reader.getnframes(),
            reader.getnchannels(),
            rate,
            lambda sizes: _pcm_windows(reader, sizes),
        )


@contextmanager
def open_sample_input(
    path: Path,
    sample_rate_hz: int | None,
    *,
    event_rows: int | None,
    event_channels: int | None,
) -> Iterator[SampleInput]:
    """Open numeric NPY, PCM16 WAV or sorted event CSV data as time rows."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        if event_rows is None or event_channels is None:
            raise ValueError("event CSV needs --rows and --channels")
        # A byte that is not UTF-8 is refused with the line that holds it, not with the header.
        with path.open(encoding="utf-8", errors="surrogateescape") as stream:
            # Read one extra character so a header suffix cannot become an event.
            header = stream.readline(65)
            if len(header) > 64 or header.strip() != "sample,channel":
                raise RecordingRefusal(
                    "event_csv_header", "event CSV requires a sample,channel header"
                )
            yield SampleInput(
                event_rows,
                event_channels,
                sample_rate_hz,
                lambda sizes: _event_windows(stream, sizes, event_rows, event_channels),
            )
        return
    if event_rows is not None or event_channels is not None:
        raise RecordingRefusal(
            "geometry_unused", "--rows and --channels apply only to event CSV input"
        )
    if suffix == ".npy":
        with refused_as("npy_unreadable", *_NPY_HEADER_FAULTS):
            array = _numeric_input(path)
        shaped = array[:, None] if array.ndim == 1 else array
        yield SampleInput(
            shaped.shape[0],
            shaped.shape[1],
            sample_rate_hz,
            lambda sizes: _npy_windows(shaped, sizes),
            array.dtype.name,
        )
    elif suffix == ".wav":
        with _open_pcm(path, sample_rate_hz) as samples:
            yield samples
    else:
        raise ValueError("sample input must be NPY, PCM16 WAV or event CSV")


@dataclass(frozen=True, slots=True)
class OutputField:
    """Name and array layout of a single decoded result."""

    name: str
    rows: int
    channels: int
    dtype: str


def _write_fields(
    fields: tuple[OutputField, ...],
    files: tuple[IO[bytes], ...],
    windows: Iterable[Mapping[str, Samples]],
) -> None:
    counts = dict.fromkeys((field.name for field in fields), 0)
    for field, stream in zip(fields, files, strict=True):
        np.lib.format.write_array_header_2_0(
            stream,
            {"shape": (field.rows, field.channels), "fortran_order": False, "descr": field.dtype},
        )
    for window in windows:
        for field, stream in zip(fields, files, strict=True):
            data = window[field.name]
            if data.ndim != 2 or data.shape[1] != field.channels:
                raise ValueError(f"decoded {field.name} has an incompatible channel layout")
            counts[field.name] += data.shape[0]
            if counts[field.name] > field.rows:
                raise ValueError(f"decoded {field.name} exceeds its declared row count")
            contiguous = np.ascontiguousarray(data, dtype=field.dtype)
            stream.write(memoryview(contiguous.reshape(-1)).cast("B"))
            del contiguous, data
        del window
    for field in fields:
        if counts[field.name] != field.rows:
            raise ValueError(f"decoded {field.name} has an incomplete row count")


def write_decoded_samples(
    path: Path,
    fields: tuple[OutputField, ...],
    windows: Iterable[Mapping[str, Samples]],
    *,
    archive: bool,
) -> None:
    """Write the selected fields as a single NPY array or a bounded-memory NPZ archive."""
    if not archive:
        with path.open("xb") as stream:
            _write_fields(fields, (stream,), windows)
        return
    first, *remaining = fields
    with ExitStack() as rollback:
        with path.open("xb") as destination:
            rollback.callback(path.unlink, missing_ok=True)
            with ZipFile(destination, "w", compression=ZIP_STORED) as output, ExitStack() as stack:
                # ZIP permits one active member. Only subsequent fields need staging.
                staged = tuple(
                    stack.enter_context(TemporaryFile(dir=path.parent)) for _ in remaining
                )
                with _open_member(output, first) as direct:
                    _write_fields(fields, (direct, *staged), windows)
                for field, spool in zip(remaining, staged, strict=True):
                    spool.seek(0)
                    with _open_member(output, field) as member:
                        copyfileobj(spool, member)
        rollback.pop_all()


def _open_member(output: ZipFile, field: OutputField) -> IO[bytes]:
    """Reserve a ZIP64 header when the array and its NPY header may cross the limit."""
    size = field.rows * field.channels * np.dtype(field.dtype).itemsize
    return output.open(f"{field.name}.npy", "w", force_zip64=size + 4096 >= ZIP64_LIMIT)
