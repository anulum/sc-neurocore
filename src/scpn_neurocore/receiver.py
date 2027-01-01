# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SCPN paired stream receiver

"""Decode and reconcile an SCPN evidence packet with its two encoded streams."""

from __future__ import annotations

import struct
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.spike_codec.aer_codec import AERSpikeCodec
from sc_neurocore.spike_codec.aer_packet import _Packet
from sc_neurocore.spike_codec.waveform_codec import (
    WAVEFORM_CODEC_MAX_DECODE_SAMPLES,
    WaveformCodec,
    WaveformDecodeResult,
    _HEADER_FORMAT,
)

from .datastream import DatastreamValidationError, _rolling_means, validate_datastream_payload


def _check_waveform_metrics(
    metrics: dict[str, Any], wave: bytes, cells: int, *, has_detector: bool
) -> None:
    """Reconcile costs after the decoder has validated the header and section boundaries."""
    original = 2 * cells
    ratio = metrics.get("compression_ratio")
    if type(ratio) not in (int, float) or ratio != original / len(wave):
        raise DatastreamValidationError("waveform compression_ratio disagrees with encoded size")
    if metrics.get("lossless_spikes") is not has_detector:
        raise DatastreamValidationError("waveform lossless_spikes disagrees with detector presence")

    offset = len(WaveformCodec.HEADER_MAGIC)
    templates = struct.unpack_from(_HEADER_FORMAT, wave, offset)[2]
    offset += struct.calcsize(_HEADER_FORMAT)
    counts = {"original_bytes": original, "n_templates": templates}
    for field in ("spike_bytes", "snippet_bytes", "background_bytes"):
        # Lossless modes store a single sample payload outside these three sections.
        length = struct.unpack_from("!I", wave, offset)[0] if has_detector else 0
        counts[field] = length
        offset += 4 + length
    for field, expected in counts.items():
        value = metrics.get(field)
        if type(value) is not int or value != expected:
            raise DatastreamValidationError(f"waveform {field} disagrees with encoded stream")


def decode_datastream_payload(
    payload: dict[str, Any],
    *,
    encoded_streams: tuple[bytes, bytes],
    backend: str = "auto",
    max_samples: int = WAVEFORM_CODEC_MAX_DECODE_SAMPLES,
) -> tuple[WaveformDecodeResult, NDArray[np.int8]]:
    """Validate both encoded streams and return the waveform result and independent AER raster.

    Parameters
    ----------
    payload : dict[str, Any]
        Bridge packet from the producer or a JSON round trip.
    encoded_streams : tuple[bytes, bytes]
        Complete waveform container followed by the complete AER container.
    backend : str, default="auto"
        Select auto, python or rust for both decoders.
    max_samples : int, default=WAVEFORM_CODEC_MAX_DECODE_SAMPLES
        Maximum time steps times channels for each stream.

    Returns
    -------
    tuple[WaveformDecodeResult, NDArray[np.int8]]
        Waveform decode result and a separate time-by-channel binary AER array.

    Raises
    ------
    DatastreamValidationError
        If ``max_samples`` is no positive integer or exceeded, a stream is missing, or the two
        streams disagree with their metadata or with each other.

    Notes
    -----
    A called function raises ``ValueError`` if the packet or either stream is invalid, exceeds the
    sample budget or disagrees with the mode, dimensions, event counts, compression metrics or
    rolling telemetry of the single recorded layer.
    """
    if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples <= 0:
        raise DatastreamValidationError("max_samples must be a positive integer")
    if encoded_streams is None:
        raise DatastreamValidationError("both encoded streams are required")
    validate_datastream_payload(payload, encoded_streams=encoded_streams)
    rows, channels = payload["spike_shape"]
    cells = rows * channels
    if cells > max_samples:
        raise DatastreamValidationError("datastream exceeds max_samples")
    wave, aer = encoded_streams
    header = _Packet.parse(aer)
    if (header.rows, header.channels) != (rows, channels):
        raise DatastreamValidationError("AER dimensions disagree with spike_shape")
    metrics = payload["aer_metrics"]
    events = metrics.get("n_events")
    if type(events) is not int or events != header.events:
        raise DatastreamValidationError("AER event count disagrees with n_events")
    spikes = cells - events if header.inverted else events
    if spikes != metrics["n_spikes"]:
        raise DatastreamValidationError("AER activity disagrees with n_spikes")

    if metrics.get("codec_type") != "aer":
        raise DatastreamValidationError("AER codec_type must be aer")
    if metrics.get("lossless") is not True:
        raise DatastreamValidationError("AER lossless must be true")
    bits = metrics.get("original_bits")
    if type(bits) is not int or bits != cells:
        raise DatastreamValidationError("AER original_bits must match the raster size")
    for field, expected in (
        ("compression_ratio", cells / (8 * len(aer))),
        ("bytes_per_event", len(aer) / max(events, 1)),
    ):
        value = metrics.get(field)
        if type(value) not in (int, float) or value != expected:
            raise DatastreamValidationError(f"AER {field} disagrees with encoded size")

    decoded = WaveformCodec.decompress(wave, backend=backend, max_samples=cells)
    if decoded.mode != payload["waveform_mode"]:
        raise DatastreamValidationError("decoded mode disagrees with waveform_mode")
    for array in (decoded.waveform, decoded.spike_raster):
        if array is not None and array.shape != (rows, channels):
            raise DatastreamValidationError("decoded dimensions disagree with waveform_shape")
    detected = payload["waveform_metrics"].get("n_spikes_detected")
    detector = decoded.spike_raster
    _check_waveform_metrics(
        payload["waveform_metrics"], wave, cells, has_detector=detector is not None
    )
    count = 0 if detector is None else np.count_nonzero(detector)
    if type(detected) is not int or detected != count:
        raise DatastreamValidationError("waveform detections disagree with n_spikes_detected")
    layers = payload["telemetry"]["layers"]
    if len(layers) != 1:
        raise DatastreamValidationError("paired decoding requires one telemetry layer")
    layer = next(iter(layers.values()))
    raster = AERSpikeCodec(backend=backend).decompress(aer)
    rate, utilization = _rolling_means(raster)
    if layer["mean_spike_rate"] != rate:
        raise DatastreamValidationError("mean_spike_rate disagrees with the AER raster")
    if layer["mean_utilization"] != utilization:
        raise DatastreamValidationError("mean_utilization disagrees with the AER raster")
    return decoded, raster
