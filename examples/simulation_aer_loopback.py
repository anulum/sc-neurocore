# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Simulation recordings over local AER datagrams

"""Export a simulated recording and analyse the events received over UDP."""

from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.cli.codec.recording import decode_recording
from sc_neurocore.comm import (
    AERDatagram,
    AERReceiver,
    AERSender,
    AERTransfer,
    receive_aer_packet,
    send_aer_packet,
)
from sc_neurocore.network import Network, Population, SpikeMonitor, TimedArray
from sc_neurocore.network.spike_recording import export_spike_recording
from sc_neurocore.network.spike_recording_descriptor import verify_simulation_recording
from sc_neurocore.neurons.equation_builder import EquationNeuron
from sc_neurocore.spike_codec import AERSpikeCodec
from sc_neurocore.spike_train_statistics import firing_rate, spike_times

CHANNELS = 20
SEED = 184
DT = 1.0 / 30_000
TICKS_PER_SECOND = 3_000_000


class EventRecorder(AERReceiver):
    """Record actual UDP coordinates before the adapter reconstructs the raster."""

    def __init__(self) -> None:
        """Let the operating system assign a loopback port."""
        super().__init__(port=0, timeout=1.0)
        self.events: list[tuple[int, int, int]] = []

    def receive_packet(self) -> AERDatagram | None:
        """Keep the absolute tick, channel and data of every received event."""
        datagram = super().receive_packet()
        if datagram is not None:
            self.events.extend((e.timestamp, e.neuron_id, e.data) for e in datagram.events)
        return datagram


def simulate(start: int, stop: int, drive: int) -> tuple[Network, SpikeMonitor]:
    """Fire on every second driven step and keep a quiet tail after the drive."""
    population = Population(
        EquationNeuron,
        CHANNELS,
        params={
            "equations": {"v": "v + I"},
            "dt": 1.0,
            "method": "map",
            "state": {"v": 0.0},
            "threshold": "v >= 2.0",
            "reset": {"v": "0.0"},
        },
    )
    stimulus = TimedArray([1.0] * drive + [0.0] * (stop - drive), dt=DT)
    stimulus.target = population
    network = Network(population, stimulus, seed=SEED)
    if start:
        network.run(start * DT, dt=DT, backend="python")
    monitor = SpikeMonitor(population)
    network.add(monitor)
    network.run((stop - start) * DT, dt=DT, backend="python")
    return network, monitor


def analyse_window(
    raster: NDArray[np.int8], transfer: AERTransfer
) -> tuple[list[list[int]], list[float]]:
    """Return absolute spike ticks and rates in Hz for every received channel.

    Use the full capture duration, including silence. The origin offsets
    the local spike times but contributes no extra samples to the rate.
    """
    geometry = (
        transfer.rows,
        transfer.channels,
        transfer.timestamp_origin,
        transfer.ticks_per_sample,
    )
    if any(isinstance(value, (bool, np.bool_)) for value in geometry):
        raise ValueError("expected integer dimensions and clock values")
    if raster.shape != (transfer.rows, transfer.channels):
        raise ValueError("received raster shape differs from the AER transfer")
    if np.ma.is_masked(raster):
        raise ValueError("masked samples cannot determine firing rates")
    samples = np.asarray(raster)
    if not np.all((samples == 0) | (samples == 1)):
        raise ValueError("expected a binary raster")
    origin, stride = int(transfer.timestamp_origin), int(transfer.ticks_per_sample)
    dt = stride / TICKS_PER_SECOND
    ticks: list[list[int]] = []
    rates: list[float] = []
    for train in samples.T:
        # Unit spacing gives exact row numbers throughout the uint32 transport range.
        rows = spike_times(train, dt=1.0)
        ticks.append([origin + int(row) * stride for row in rows])
        rates.append(firing_rate(train, dt=dt))
    return ticks, rates


def relay(
    descriptor: Path, start: int, stop: int, drive: int, sender: str, receiver: str
) -> dict[str, object]:
    """Reopen one capture, send its active events and check the complete window."""
    network, monitor = simulate(start, stop, drive)
    export_spike_recording(
        network,
        monitor,
        descriptor,
        codec="aer",
        backend=sender,
        frame_rows=11,
        allow_partial=bool(start),
    )
    saved = verify_simulation_recording(descriptor)
    np.testing.assert_equal(
        (saved.start_step, saved.stop_step, saved.channels, saved.step_seconds, saved.network_seed),
        (start, stop, CHANNELS, DT, SEED),
    )
    output = descriptor.with_suffix(".npy")
    decode_recording(saved.codec_path, output, field_name="raster", backend=receiver)
    raster = np.load(output, allow_pickle=False)
    steps, channels = monitor.raster_data()
    expected = np.zeros((stop - start, CHANNELS), dtype=np.int8)
    # The accumulator resets after every second input, including before a late capture.
    indices = np.arange(start, stop)
    expected[(indices < drive) & (indices % 2 == 1)] = 1
    np.testing.assert_array_equal(raster, expected)

    stride = round(saved.step_seconds * TICKS_PER_SECOND)
    np.testing.assert_equal(stride / TICKS_PER_SECOND, saved.step_seconds)
    encoder = AERSpikeCodec(backend=sender)
    decoder = AERSpikeCodec(backend=receiver)
    np.testing.assert_equal((encoder.backend, decoder.backend), (sender, receiver))
    packet, _ = encoder.compress(raster)
    with closing(EventRecorder()) as rx, closing(AERSender(port=rx.bound_port)) as tx:
        transfer = send_aer_packet(
            tx,
            packet,
            codec=encoder,
            timestamp_origin=saved.start_step * stride,
            ticks_per_sample=stride,
        )
        # The application passes the transfer description separately, even for silence.
        restored = receive_aer_packet(rx, transfer, codec=decoder)
    absolute = sorted(
        (int(step) * stride, int(ch), 0) for step, ch in zip(steps, channels, strict=True)
    )
    np.testing.assert_equal(sorted(rx.events), absolute)
    np.testing.assert_equal(restored.packet, packet)
    received = decoder.decompress(restored.packet)
    np.testing.assert_array_equal(received, expected)
    ticks, rates = analyse_window(received, transfer)
    observed = sorted((tick, ch, 0) for ch, train in enumerate(ticks) for tick in train)
    np.testing.assert_equal(observed, absolute)
    duration = (stop - start) * saved.step_seconds
    np.testing.assert_allclose(rates, expected.sum(axis=0) / duration, rtol=1e-12, atol=0.0)
    return {
        "window": descriptor.stem,
        "sender": encoder.backend,
        "receiver": decoder.backend,
        "seed": saved.network_seed,
        "rows": transfer.rows,
        "channels": transfer.channels,
        "origin": transfer.timestamp_origin,
        "ticks_per_sample": transfer.ticks_per_sample,
        "ticks_per_second": TICKS_PER_SECOND,
        "channel_spike_ticks": ticks,
        "channel_rates_hz": rates,
        "events": len(rx.events),
        "first_tick": min((e[0] for e in rx.events), default=None),
        "last_tick": max((e[0] for e in rx.events), default=None),
        "datagrams": transfer.packet_count,
        "packet_sha256": sha256(packet).hexdigest(),
    }


def main() -> None:
    """Check complete, late and silent captures with the selected codec pair."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sender", choices=("python", "rust"), default="python")
    parser.add_argument("--receiver", choices=("python", "rust"), default="python")
    args = parser.parse_args()
    windows = [("full", 0, 1000, 76), ("late", 6, 17, 8), ("silent", 0, 17, 0)]
    with TemporaryDirectory() as directory:
        reports = [
            relay(Path(directory) / f"{name}.json", start, stop, drive, args.sender, args.receiver)
            for name, start, stop, drive in windows
        ]
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
