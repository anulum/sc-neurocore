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
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.cli.codec.file import unique_json_fields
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


SEED = 184
WINDOWS = {"full": (0, 61, 23), "late": (6, 17, 12), "silent": (0, 17, 0)}


def capture_metadata(start: int, drive: int) -> dict[str, object]:
    """Describe the simulation clock, channel order and input stimulus."""
    return {
        "network_seed": SEED,
        "timestamp_origin": start * 1000,
        "ticks_per_sample": 1000,
        "tick_hz": 1_000_000,
        "input_scale": 0.25,
        "drive_steps": drive,
        "channels": [f"source_channel_{i}" for i in range(4)],
    }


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
    network = Network(*populations, *stimuli, *monitors, seed=SEED)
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

    def integer(value: object) -> int:
        """Widen acquisition counters before arithmetic or JSON serialisation."""
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError("expected integer observation dimensions and clock values")
        return int(value)

    rate = integer(tick_hz)
    rows, channels = integer(transfer.rows), integer(transfer.channels)
    if rate <= 0 or raster.shape != (rows, channels):
        raise ValueError("expected a positive clock and matching raster dimensions")
    if not channels:
        raise ValueError("an observation requires at least one channel")
    if np.ma.is_masked(raster):
        raise ValueError("masked samples cannot describe observed activity")
    if not np.all((raster == 0) | (raster == 1)):
        raise ValueError("expected a binary observation raster")

    def nanoseconds(tick: int) -> int:
        """Reject fractional nanoseconds instead of altering event timing."""
        value, remainder = divmod(tick * 1_000_000_000, rate)
        if remainder:
            raise ValueError(f"tick {tick} is not an integer number of nanoseconds")
        return value

    origin, stride = integer(transfer.timestamp_origin), integer(transfer.ticks_per_sample)
    start = nanoseconds(origin)
    stop = nanoseconds(origin + rows * stride)
    if stop - start < 2:
        raise ValueError("the inclusive observation needs at least two nanoseconds")
    events = [
        (nanoseconds(origin + int(row) * stride), int(channel))
        for row, channel in np.argwhere(raster)
    ]
    return start, stop, events


def control_fractions(
    data: bytes, expected: dict[str, dict[str, float]]
) -> dict[str, dict[str, float]]:
    """Require exactly one floating-point fraction per channel and observation window."""
    features = json.loads(data, object_pairs_hook=unique_json_fields)
    if not isinstance(features, dict) or features.keys() != expected.keys():
        raise ValueError("Control returned different observation windows")
    for name, fractions in expected.items():
        values = features[name]
        if values != fractions or not all(isinstance(v, float) for v in values.values()):
            raise ValueError(f"Control fractions disagree with the {name} raster")
    return features


def observe_windows(
    captures: dict[str, tuple[NDArray[np.int8], AERTransfer, int]],
    control_python: str,
) -> dict[str, dict[str, object]]:
    """Send all verified windows through one offline Control process."""
    windows = {
        name: (*event_window(raster, transfer, hz), raster.shape[1])
        for name, (raster, transfer, hz) in captures.items()
    }
    worker = Path(__file__).with_name("scpn_control_features.py")
    # Isolated script mode omits the checkout from the import path.
    limits = Path(__file__).resolve().parents[1] / "tools" / "host_limits.py"
    time_limit = runpy.run_path(str(limits))["time_limit"]
    completed = subprocess.run(
        [control_python, "-I", "-B", str(worker)],
        input=json.dumps(windows, allow_nan=False).encode(),
        stdout=subprocess.PIPE,
        check=True,
        timeout=time_limit(60),
    )
    expected = {
        name: {
            f"aer_{i}": float(n) / max(1, len(windows[name][2]))
            for i, n in enumerate(raster.sum(axis=0))
        }
        for name, (raster, _, _) in captures.items()
    }
    features = control_fractions(completed.stdout, expected)
    result: dict[str, dict[str, object]] = {}
    for name, (start, stop, events, _) in windows.items():
        result[name] = {
            "start_ns": start,
            "stop_ns_exclusive": stop,
            "events": len(events),
            "features": features[name],
        }
    return result


def observe(
    raster: NDArray[np.int8],
    transfer: AERTransfer,
    tick_hz: int,
    *,
    control_python: str = sys.executable,
) -> dict[str, object]:
    """Read a single observation with the selected Control interpreter."""
    return observe_windows({"window": (raster, transfer, tick_hz)}, control_python)["window"]


def verified_transfer(
    start: int, stop: int, drive: int, sender: str, receiver: str, *, save: Path | None = None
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
        metadata=capture_metadata(start, drive),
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
    if save is not None:
        save.mkdir()
        (save / "waveform.bin").write_bytes(waveform)
        (save / "events.bin").write_bytes(received.packet)
        (save / "packet.json").write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    return decoded, transfer, int(clock["tick_hz"])


def read_component(path: Path) -> bytes:
    """Bound each short example file before parsing it."""
    with path.open("rb") as stream:
        data = stream.read(65537)
    if len(data) > 65536:
        raise ValueError("observation file exceeds 64 KiB")
    return data


def replay_window(
    folder: Path, name: str, receiver: str
) -> tuple[NDArray[np.int8], AERTransfer, int]:
    """Recover an observation from the three saved files without simulation or UDP."""
    start, stop, drive = WINDOWS[name]
    folder = folder / name
    payload = json.loads(
        read_component(folder / "packet.json"), object_pairs_hook=unique_json_fields
    )
    rows = stop - start
    if not isinstance(payload, dict) or (
        payload.get("source_name") != "simulated_population"
        or payload.get("source_mode") != "simulation"
        or payload.get("waveform_mode") != "lossless_rice"
        or payload.get("spike_shape") != [rows, 4]
        or json.dumps(payload.get("metadata"), sort_keys=True)
        != json.dumps(capture_metadata(start, drive), sort_keys=True)
    ):
        raise ValueError("unexpected simulation window")
    recovered, raster = decode_datastream_payload(
        payload,
        encoded_streams=(
            read_component(folder / "waveform.bin"),
            read_component(folder / "events.bin"),
        ),
        backend=receiver,
        max_samples=rows * 4,
    )
    steps = np.arange(start, stop)[:, None]
    driven = steps < drive
    if not np.array_equal(recovered.waveform, driven * (4, 2, 1, 0)):
        raise ValueError("waveform disagrees with simulation schedule")
    # Each reset follows eight quarter-units of input, counted from step zero.
    expected = np.zeros_like(raster)
    expected[:, :3] = driven & ((steps + 1) % (2, 4, 8) == 0)
    if not np.array_equal(raster, expected):
        raise ValueError("raster disagrees with simulation schedule")
    clock = payload["metadata"]
    transfer = AERTransfer(rows, 4, 0, 0, clock["timestamp_origin"], clock["ticks_per_sample"])
    return raster, transfer, int(clock["tick_hz"])


def relay(
    start: int,
    stop: int,
    drive: int,
    sender: str,
    receiver: str,
    *,
    control_python: str = sys.executable,
) -> dict[str, object]:
    """Feed only verified events and their clock to the offline observation."""
    return observe(
        *verified_transfer(start, stop, drive, sender, receiver), control_python=control_python
    )


def main(argv: list[str] | None = None) -> None:
    """Print complete, late and quiet observations without driving a controller."""
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("--sender", "--receiver"):
        parser.add_argument(option, choices=("python", "rust"), default="python")
    parser.add_argument(
        "--control-python",
        default=sys.executable,
        help="Python executable with SCPN Control installed",
    )
    files = parser.add_mutually_exclusive_group()
    files.add_argument("--save", type=Path, help="save verified windows in a new directory")
    files.add_argument("--replay", type=Path, help="read saved windows without simulation or UDP")
    args = parser.parse_args(argv)
    if args.replay is not None:
        captures = {name: replay_window(args.replay, name, args.receiver) for name in WINDOWS}
        result = observe_windows(captures, args.control_python)
    elif args.save is None:
        captures = {
            name: verified_transfer(*params, args.sender, args.receiver)
            for name, params in WINDOWS.items()
        }
        result = observe_windows(captures, args.control_python)
    else:
        if args.save.exists():
            parser.error("save directory already exists")
        with TemporaryDirectory(dir=args.save.parent) as tmp:
            staging = Path(tmp) / "windows"
            staging.mkdir()
            captures = {
                name: verified_transfer(
                    *params,
                    args.sender,
                    args.receiver,
                    save=staging / name,
                )
                for name, params in WINDOWS.items()
            }
            result = observe_windows(captures, args.control_python)
            staging.rename(args.save)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
