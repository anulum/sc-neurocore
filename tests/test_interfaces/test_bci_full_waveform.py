# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Full waveform and event delivery from the closed loop

"""Check electrode reconstruction and event delivery across both BCI streams."""

from __future__ import annotations

import json

import numpy as np
import pytest

from sc_neurocore.interfaces.bci_closed_loop import ClosedLoopBCIConfig, ClosedLoopBCITemplate
from sc_neurocore.spike_codec import AERSpikeCodec, WaveformCodec
from scpn_neurocore import build_datastream_packet, decode_datastream_payload


@pytest.mark.parametrize("active", [False, True])
def test_full_window_reaches_the_receiver_with_independent_events(active: bool) -> None:
    """Check both loop payloads against a separately published reference window.

    Parameters
    ----------
    active : bool
        Insert events on the first, middle and last electrodes. Without events
        the last block tests a spatial ramp with increments below one code step.
    """
    samples = np.zeros((96, 64), dtype=np.float32)
    samples[-16:] = 7 + np.arange(64, dtype=np.float32) / 8
    raster = np.zeros_like(samples, dtype=np.int8)
    if active:
        raster[[1, 40, 95], [0, 31, 63]] = 1
        samples[raster == 1] = -100
    loop = ClosedLoopBCITemplate(
        ClosedLoopBCIConfig(n_channels=64, waveform_mode="full", quantize_bits=4)
    )
    frame = loop.process_window(samples, window_start_us=800)
    captured: list[tuple[bytes, bytes]] = []
    packet = build_datastream_packet(
        waveform=samples,
        spike_raster=raster,
        source_name="electrodes",
        source_mode="fixture",
        waveform_codec=WaveformCodec(mode="full", quantize_bits=4, backend="python"),
        aer_codec=AERSpikeCodec(timestamp_bits=16, backend="python"),
        on_encoded=captured.append,
    )
    streams = frame.compressed_waveform, frame.aer_payload
    assert captured == [streams]
    decoded, events = decode_datastream_payload(
        json.loads(json.dumps(packet.to_bridge_dict())),
        encoded_streams=streams,
        backend="python",
        max_samples=samples.size,
    )
    assert decoded.mode == "full" and decoded.waveform is not None
    assert decoded.waveform.shape == samples.shape
    assert np.isfinite(decoded.waveform).all()
    if not active:
        np.testing.assert_array_equal(decoded.waveform, np.rint(samples))
        assert decoded.waveform[-1, -1] == 15
    np.testing.assert_array_equal(decoded.spike_raster, raster)
    np.testing.assert_array_equal(events, raster)
    np.testing.assert_array_equal(frame.spike_raster, raster)
    assert frame.feedback.timestamp_us == 800
    np.testing.assert_array_equal(frame.feedback.values, raster.max(axis=0))
    assert frame.feedback.active_count == int(raster.sum())
