# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Offline rate features from a simulated AER transfer

"""Convert a received simulation raster to SCPN Control rate features."""

from __future__ import annotations

import argparse
from contextlib import closing
from importlib import import_module
import json

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.comm import (
    AERReceiver,
    AERSender,
    AERTransfer,
    receive_aer_packet,
    send_aer_packet,
)
from sc_neurocore.network import Network, Population, SpikeMonitor, TimedArray
from sc_neurocore.neurons.equation_builder import EquationNeuron
from sc_neurocore.spike_codec import AERSpikeCodec, WaveformCodec
from scpn_neurocore import (
    build_datastream_packet,
    decode_datastream_payload,
    validate_datastream_payload,
)


def monitor_raster(start: int, stop: int, drive: int, step: float) -> NDArray[np.int8]:
    """Produce a real simulation raster with an explicitly attached monitor interval."""
    return monitor_capture(start, stop, drive, step)[1]


def monitor_capture(
    start: int, stop: int, drive: int, step: float
) -> tuple[NDArray[np.int16], NDArray[np.int8]]:
    """Capture quarter-unit input samples and spikes for the same monitored rows."""
    inputs = np.zeros((stop, 4), dtype=np.int16)
    inputs[:drive] = (4, 2, 1, 0)
    populations = []
    stimuli = []
    for channel in range(inputs.shape[1]):
        population = Population(
            EquationNeuron,
            1,
            label=f"source_channel_{channel}",
            params={
                "equations": {"v": "v + I"},
                "dt": 1.0,
                "method": "map",
                "state": {"v": 0.0},
                "threshold": "v >= 2.0",
                "reset": {"v": "0.0"},
            },
        )
        values = inputs[:, channel] / 4.0
        stimulus = TimedArray(values, dt=step)
        stimulus.target = population
        populations.append(population)
        stimuli.append(stimulus)
    monitors = [SpikeMonitor(population) for population in populations]
    network = Network(*populations, *stimuli, *monitors, seed=184)
    if start:
        network.run(start * step, dt=step)
        monitors = [SpikeMonitor(population) for population in populations]
        for monitor in monitors:
            network.add(monitor)
    network.run((stop - start) * step, dt=step)
    result = np.zeros((stop - start, 4), dtype=np.int8)
    for channel, monitor in enumerate(monitors):
        absolute, _ = monitor.raster_data()
        np.testing.assert_equal(np.all((absolute >= start) & (absolute < stop)), True)
        result[absolute - start, channel] = 1
    return inputs[start:stop], result


def event_window(
    raster: NDArray[np.int8], transfer: AERTransfer, tick_hz: int
) -> tuple[int, int, list[tuple[int, int]]]:
    """Return absolute nanosecond bounds and ordered (time, channel) pairs."""
    if tick_hz <= 0 or raster.shape != (transfer.rows, transfer.channels):
        raise ValueError("expected a positive clock and matching raster dimensions")

    def nanoseconds(tick: int) -> int:
        """Reject fractional nanoseconds instead of altering event timing."""
        value, remainder = divmod(tick * 1_000_000_000, tick_hz)
        if remainder:
            raise ValueError(f"tick {tick} is not an integer number of nanoseconds")
        return value

    origin, stride = transfer.timestamp_origin, transfer.ticks_per_sample
    start = nanoseconds(origin)
    stop = nanoseconds(origin + transfer.rows * stride)
    if stop - start < 2:
        raise ValueError("the inclusive observation needs at least two nanoseconds")
    events = [
        (nanoseconds(origin + int(row) * stride), int(channel))
        for row, channel in np.argwhere(raster)
    ]
    return start, stop, events


def observe(raster: NDArray[np.int8], transfer: AERTransfer, tick_hz: int) -> dict[str, object]:
    """Feed the received half-open window into an inclusive offline observation."""
    start, stop, events = event_window(raster, transfer, tick_hz)
    api = import_module("scpn_control.scpn.observation")
    buffer = api.SpikeBuffer(capacity=max(1, len(events)))
    for time_ns, channel in events:
        buffer.push(api.SpikeEvent(neuron_id=channel, timestamp_ns=time_ns))
    observation = api.AERControlObservation(
        timestamp_ns=stop - 1,
        spike_stream=buffer,
        decode_window_ns=stop - start - 1,
        n_features=transfer.channels,
        require_monotonic=True,
    )
    features = observation.to_feature_mapping()
    expected = {
        f"aer_{i}": float(count) / max(1, len(events)) for i, count in enumerate(raster.sum(axis=0))
    }
    np.testing.assert_equal(features, expected)
    np.testing.assert_equal(len(buffer), 0)
    return {
        "start_ns": start,
        "stop_ns_exclusive": stop,
        "events": len(events),
        "features": features,
    }


def verified_transfer(
    start: int, stop: int, drive: int, sender: str, receiver: str
) -> tuple[NDArray[np.int8], AERTransfer, int]:
    """Verify the simulation input and UDP event bytes before deriving features."""
    samples, raster = monitor_capture(start, stop, drive, 0.001)
    encoder = AERSpikeCodec(backend=sender)
    decoder = AERSpikeCodec(backend=receiver)
    np.testing.assert_equal((encoder.backend, decoder.backend), (sender, receiver))
    streams: list[tuple[bytes, bytes]] = []
    evidence = build_datastream_packet(
        waveform=samples,
        spike_raster=raster,
        source_name="simulated_population",
        source_mode="simulation",
        waveform_codec=WaveformCodec(mode="lossless_rice", backend=sender),
        aer_codec=encoder,
        metadata={
            "timestamp_origin": start * 1000,
            "ticks_per_sample": 1000,
            "tick_hz": 1_000_000,
            "input_scale": 0.25,
        },
        on_encoded=streams.append,
    )
    payload = json.loads(json.dumps(evidence.to_bridge_dict(), allow_nan=False))
    ((waveform, packet),) = streams
    validate_datastream_payload(payload, encoded_streams=(waveform, packet))
    clock = payload["metadata"]
    with (
        closing(AERReceiver(port=0, timeout=1.0)) as rx,
        closing(AERSender(port=rx.bound_port)) as tx,
    ):
        transfer = send_aer_packet(
            tx,
            packet,
            codec=encoder,
            timestamp_origin=clock["timestamp_origin"],
            ticks_per_sample=clock["ticks_per_sample"],
        )
        received = receive_aer_packet(rx, transfer, codec=decoder)
    recovered, decoded = decode_datastream_payload(
        payload,
        encoded_streams=(waveform, received.packet),
        backend=receiver,
        max_samples=samples.size,
    )
    np.testing.assert_array_equal(recovered.waveform, samples)
    np.testing.assert_array_equal(decoded, raster)
    return decoded, transfer, int(clock["tick_hz"])


def relay(start: int, stop: int, drive: int, sender: str, receiver: str) -> dict[str, object]:
    """Feed only verified events and their clock to the offline observation."""
    return observe(*verified_transfer(start, stop, drive, sender, receiver))


def main() -> None:
    """Print complete, late and quiet observations without driving a controller."""
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("--sender", "--receiver"):
        parser.add_argument(option, choices=("python", "rust"), default="python")
    args = parser.parse_args()
    windows = {"full": (0, 61, 23), "late": (6, 17, 12), "silent": (0, 17, 0)}
    result = {name: relay(*params, args.sender, args.receiver) for name, params in windows.items()}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
