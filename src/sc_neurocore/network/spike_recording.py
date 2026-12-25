# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Encode observed simulation spikes

"""Write observed network events with a verified codec and an exact source clock."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.cli.codec.file import MAX_FRAME_VALUES, CodecFileHeader, atomic_codec_output
from sc_neurocore.cli.codec.recording import encode_recording_windows
from sc_neurocore.spike_codec import describe_codec

from .spike_recording_descriptor import (
    SimulationSpikeRecording,
    check_lossless_raster_header,
    integer_sample_rate,
)

if TYPE_CHECKING:
    from ._spike_capture import SpikeCapture
    from .monitor import SpikeMonitor
    from .network import Network


def _capture(network: Network, monitor: SpikeMonitor, allow_partial: bool) -> SpikeCapture:
    observed = network._spike_captures.get(monitor)
    if (
        observed is None
        or observed.source_revision != monitor._source_revision
        or monitor not in network.spike_monitors
        or observed.stop_step != network._elapsed_steps
    ):
        raise ValueError("monitor has no authoritative capture for the completed network run")
    if observed.start_step != 0 and not allow_partial:
        raise ValueError("monitor did not capture the full run; request an explicit partial window")
    if type(observed.network_seed) is not int or observed.network_seed < 0:
        raise ValueError("simulation recording requires a non-negative integer network seed")
    return observed


def _sample_windows(
    monitor: SpikeMonitor, observed: SpikeCapture, sizes: Iterable[int]
) -> Iterator[NDArray[np.int8]]:
    """Build binary windows from the complete event range recorded by the network."""
    steps, channels = monitor.raster_data()
    if (
        steps.ndim != 1
        or channels.shape != steps.shape
        or steps.size < observed.event_stop
        or steps.dtype.kind not in "iu"
        or channels.dtype.kind not in "iu"
    ):
        raise ValueError(
            "monitor event arrays must cover the captured interval with paired integer indices"
        )
    events = slice(observed.event_start, observed.event_stop)
    steps = steps[events]
    channels = channels[events]
    if np.ma.is_masked(steps) or np.ma.is_masked(channels):
        raise ValueError("captured monitor events contain masked step or neuron indices")
    order = np.lexsort((channels, steps))
    steps = steps[order]
    channels = channels[order]
    if (
        np.any(steps < observed.start_step)
        or np.any(steps >= observed.stop_step)
        or np.any(channels < 0)
        or np.any(channels >= observed.channels)
    ):
        raise ValueError("monitor event lies outside its captured interval or population")
    if np.any((steps[1:] == steps[:-1]) & (channels[1:] == channels[:-1])):
        raise ValueError("duplicate monitor events cannot be represented by a binary raster")
    cursor = 0
    start = observed.start_step
    for rows in sizes:
        end = int(np.searchsorted(steps, start + rows))
        window = np.zeros((rows, observed.channels), dtype=np.int8)
        window[steps[cursor:end] - start, channels[cursor:end]] = 1
        yield window
        cursor = end
        start += rows


def _recording_header(
    capture: SpikeCapture, codec: str, variant: str | None, frame_rows: int | None
) -> CodecFileHeader:
    descriptor = describe_codec(codec)
    chosen = descriptor.variant(variant)
    if frame_rows is None:
        frame_rows = min(4096, MAX_FRAME_VALUES // max(capture.channels, 1))
    header = CodecFileHeader(
        descriptor.name,
        chosen.name,
        capture.stop_step - capture.start_step,
        capture.channels,
        frame_rows,
        integer_sample_rate(capture.dt_seconds),
        {},
    )
    check_lossless_raster_header(header)
    return header


def _file_identity(path: Path) -> tuple[str, int]:
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        return hashlib.file_digest(stream, "sha256").hexdigest(), size


def _publish_codec(staged: Path, destination: Path, digest: str, size: int) -> None:
    try:
        os.link(staged, destination)
    except FileExistsError:
        # The immutable name may already be referenced by another descriptor.
        pass
    if _file_identity(destination) != (digest, size):
        raise ValueError("content-addressed codec file differs from the completed recording")


def export_spike_recording(
    network: Network,
    monitor: SpikeMonitor,
    descriptor: Path,
    *,
    codec: str = "streaming",
    variant: str | None = None,
    frame_rows: int | None = None,
    backend: str = "auto",
    allow_partial: bool = False,
    overwrite: bool = False,
) -> SimulationSpikeRecording:
    """Export one contiguous, authoritative simulation spike window.

    Parameters
    ----------
    network, monitor
        Completed simulation and one of its registered population monitors.
        Distributed simulations can export only on the aggregate rank.
    descriptor
        Destination JSON file with a sibling content-addressed codec file.
        The parent directory must already exist. Publish the descriptor last.
    codec, variant
        A lossless binary raster family and optional variant.
    frame_rows
        Maximum sample rows in each codec packet.
    backend
        Codec implementation selector. Independent of the simulation backend.
    allow_partial
        Export the explicit captured interval when monitoring began after
        step zero or a single capture cannot describe earlier runs.
        Changing the monitored population starts a new interval on the next
        run with a stable source. A run that changes source cannot be exported.
    overwrite
        Replace the descriptor after the new codec file is complete. Existing
        content-addressed codec files remain available to other readers.

    Returns
    -------
    SimulationSpikeRecording
        Source clock, absolute interval, seed, shape and codec identity.

    Raises
    ------
    ValueError
        The capture is incomplete, contains masked event coordinates or is
        incompatible with the selected codec.
    OSError
        An output cannot be published. A descriptor cannot point to a
        partially published codec file.
    """
    observed = _capture(network, monitor, allow_partial)
    header = _recording_header(observed, codec, variant, frame_rows)
    if not overwrite and (descriptor.exists() or descriptor.is_symlink()):
        raise FileExistsError(f"output already exists: {descriptor}")
    with TemporaryDirectory(
        prefix=".sc-neurocore-spike-recording-", dir=descriptor.parent
    ) as scratch:
        staged = Path(scratch) / "recording.sc-codec"
        encode_recording_windows(
            staged,
            header,
            _sample_windows(monitor, observed, header.frame_sizes()),
            backend=backend,
        )
        digest, size = _file_identity(staged)
        codec_path = descriptor.with_name(f"{digest}.sc-codec")
        recording = SimulationSpikeRecording(
            codec_path=codec_path,
            codec_sha256=digest,
            codec_size_bytes=size,
            start_step=observed.start_step,
            stop_step=observed.stop_step,
            channels=observed.channels,
            step_seconds=observed.dt_seconds,
            network_seed=observed.network_seed,
            mpi_rank=observed.mpi_rank,
        )
        data = recording.descriptor_bytes()
        _publish_codec(staged, codec_path, digest, size)
        with (
            atomic_codec_output(descriptor, codec_path, overwrite) as pending,
            pending.open("xb") as stream,
        ):
            stream.write(data)
    return recording
