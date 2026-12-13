# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SCPN wheel exchange

"""Exercise both installed packet readers without test-only dependencies."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from sc_neurocore.spike_codec import AERSpikeCodec, WaveformCodec
from scpn_neurocore import build_datastream_packet, decode_datastream_payload


def _publish_window(
    directory: Path, mode: str, active: bool, backend: str, events: AERSpikeCodec
) -> None:
    """Write one bridge packet and its two original streams without raw arrays."""
    directory.mkdir(parents=True)
    samples = np.zeros((65, 4), dtype=np.int16)
    if mode in ("lossless", "lossless_rice"):
        samples[:] = np.arange(samples.size, dtype=np.int16).reshape(samples.shape)
        samples[0, :2] = (-32768, 32767)
    elif active:
        samples[:, 2] = 7
        samples[32, 3] = -1024
    raster = np.zeros(samples.shape, dtype=np.int8)
    if active:
        raster[::8, :2] = 1
    pairs: list[tuple[bytes, bytes]] = []
    packet = build_datastream_packet(
        waveform=samples,
        spike_raster=raster,
        source_name=directory.name,
        source_mode="fixture",
        waveform_codec=WaveformCodec(mode=mode, backend=backend),
        aer_codec=events,
        metadata={"sample_period_ns": 1000, "first_tick": 17},
        on_encoded=pairs.append,
    )
    ((wave, aer),) = pairs
    (directory / "packet.json").write_bytes(
        json.dumps(packet.to_bridge_dict(), sort_keys=True).encode()
    )
    (directory / "waveform.bin").write_bytes(wave)
    (directory / "events.bin").write_bytes(aer)


def _window_report(directory: Path, mode: str, active: bool, backend: str) -> dict[str, str]:
    """Compare exact event positions and mode-specific outputs after a disk read."""
    assert sorted(p.name for p in directory.iterdir()) == [
        "events.bin",
        "packet.json",
        "waveform.bin",
    ]
    evidence = (directory / "packet.json").read_bytes()
    pair = (directory / "waveform.bin").read_bytes(), (directory / "events.bin").read_bytes()
    payload = json.loads(evidence)
    decoded, raster = decode_datastream_payload(
        payload, encoded_streams=pair, backend=backend, max_samples=260
    )
    assert payload["source_name"] == directory.name
    assert payload["metadata"] == {"sample_period_ns": 1000, "first_tick": 17}
    assert payload["waveform_mode"] == decoded.mode == mode
    expected = np.zeros((65, 4), dtype=np.int8)
    if active:
        expected[::8, :2] = 1
    np.testing.assert_array_equal(raster, expected)
    report = {
        "packet": hashlib.sha256(evidence).hexdigest(),
        "waveform": hashlib.sha256(pair[0]).hexdigest(),
        "aer": hashlib.sha256(pair[1]).hexdigest(),
        "raster": hashlib.sha256(raster.tobytes()).hexdigest(),
    }
    samples = decoded.waveform
    if mode in ("lossless", "lossless_rice"):
        assert decoded.lossless_waveform and decoded.spike_raster is None
        assert samples is not None
        original = np.arange(260, dtype=np.int16).reshape(65, 4)
        original[0, :2] = (-32768, 32767)
        np.testing.assert_array_equal(samples, original)
        report["samples"] = hashlib.sha256(samples.astype("<i2", copy=False).tobytes()).hexdigest()
    else:
        assert not decoded.lossless_waveform and decoded.spike_raster is not None
        detected = np.zeros_like(expected)
        detected[32, 3] = int(active)
        np.testing.assert_array_equal(decoded.spike_raster, detected)
        report["detector"] = hashlib.sha256(decoded.spike_raster.tobytes()).hexdigest()
        if mode == "spike":
            assert samples is None
        else:
            assert samples is not None and np.isfinite(samples).all()
            assert (samples[32, 3] < 0) == active
            report["reconstruction"] = hashlib.sha256(
                samples.astype("<f4", copy=False).tobytes()
            ).hexdigest()
    return report


def paired_receipt(folder: Path, backend: str, *, writing: bool) -> dict[str, dict[str, str]]:
    """Verify each installed writer locally and each opposite reader after transfer."""
    reports = {}
    events = AERSpikeCodec(backend=backend)
    assert events.backend == backend
    for mode in ("lossless", "lossless_rice", "spike", "waveform", "full"):
        for activity in ("active", "silent"):
            case = f"{mode}-{activity}"
            directory = folder / case
            active = activity == "active"
            if writing:
                _publish_window(directory, mode, active, backend, events)
            reports[case] = _window_report(directory, mode, active, backend)
    return reports
