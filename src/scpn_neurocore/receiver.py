# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SCPN paired stream receiver

"""Decode and reconcile an SCPN evidence packet with its two encoded streams."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.spike_codec.aer_codec import AERSpikeCodec
from sc_neurocore.spike_codec.aer_packet import _Packet
from sc_neurocore.spike_codec.waveform_codec import (
    WAVEFORM_CODEC_MAX_DECODE_SAMPLES,
    WaveformCodec,
    WaveformDecodeResult,
)

from .datastream import DatastreamValidationError, validate_datastream_payload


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
    payload : dict
        Bridge packet from the producer or a JSON round trip.
    encoded_streams : tuple of bytes
        Complete waveform container followed by the complete AER container.
    backend : str
        Select auto, python or rust for both decoders.
    max_samples : int
        Maximum time steps times channels for each stream.

    Returns
    -------
    tuple
        Waveform decode result and a separate time-by-channel binary AER array.

    Raises
    ------
    ValueError
        If the packet or either stream is invalid, exceeds the sample budget
        or disagrees with the mode, dimensions, event counts or AER metrics.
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
    count = 0 if detector is None else np.count_nonzero(detector)
    if type(detected) is not int or detected != count:
        raise DatastreamValidationError("waveform detections disagree with n_spikes_detected")
    raster = AERSpikeCodec(backend=backend).decompress(aer)
    return decoded, raster
