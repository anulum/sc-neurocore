#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Installed simulation recording acceptance

"""Check a persisted simulation window against the original monitor in each wheel profile."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.cli.codec.recording import decode_recording
from sc_neurocore.network import Network, PoissonInput, Population, SpikeMonitor
from sc_neurocore.network.spike_recording import export_spike_recording
from sc_neurocore.network.spike_recording_descriptor import verify_simulation_recording
from sc_neurocore.neurons.equation_builder import EquationNeuron
from sc_neurocore.spike_codec import list_codec_descriptors

CHANNELS = 4
SEED = 184
ROWS = 61
FRAME_ROWS = 17


@dataclass(frozen=True)
class Window:
    """One monitor interval with an independent raster reconstructed from absolute steps."""

    name: str
    start: int
    dt: float
    sample_rate: int | None
    network: Network
    monitor: SpikeMonitor
    raster: NDArray[np.int8]


def _simulate(name: str, start: int, dt: float, rate: int | None) -> Window:
    """Capture an active, late or silent window through the public simulation API."""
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
    drive = PoissonInput(
        CHANNELS, rate_hz=0 if name == "silent" else 200, weight=1, dt=dt, seed=725
    )
    drive.target = population
    network = Network(population, drive, seed=SEED)
    if start:
        network.run(start * dt, dt=dt, backend="python")
    monitor = SpikeMonitor(population)
    network.add(monitor)
    network.run(ROWS * dt, dt=dt, backend="python")
    steps, channels = monitor.raster_data()
    expected = np.zeros((ROWS, CHANNELS), dtype=np.int8)
    if np.any(steps < start) or np.any(steps >= start + ROWS) or np.any(channels < 0):
        raise ValueError("monitor events lie outside the selected interval or population")
    expected[steps - start, channels] = 1
    if int(expected.sum()) != len(steps) or (len(steps) == 0) != (name == "silent"):
        raise ValueError("monitor event count disagrees with the recording scenario")
    return Window(name, start, dt, rate, network, monitor, expected)


def _round_trips(
    work: Path, window: Window, codec: str, variant: str, backends: tuple[str, ...]
) -> list[dict[str, object]]:
    """Reopen each descriptor and compare independently decoded files with the monitor."""
    results = []
    reference = None
    for encoder in backends:
        directory = work / window.name / codec / variant / encoder
        directory.mkdir(parents=True)
        descriptor = directory / "simulation.json"
        exported = export_spike_recording(
            window.network,
            window.monitor,
            descriptor,
            codec=codec,
            variant=variant,
            backend=encoder,
            frame_rows=FRAME_ROWS,
            allow_partial=window.start != 0,
        )
        saved = verify_simulation_recording(descriptor)
        if (
            saved != exported
            or saved.network_seed != SEED
            or saved.channels != CHANNELS
            or saved.mpi_rank is not None
            or saved.start_step != window.start
            or saved.stop_step != window.start + ROWS
            or saved.step_seconds != window.dt
        ):
            raise ValueError("the descriptor lost simulation provenance or clock precision")
        data = descriptor.read_bytes()
        if reference is not None and reference != data:
            raise ValueError("simulation descriptor or framed recording differs across encoders")
        reference = data
        for decoder in backends:
            output = directory / f"{decoder}.npy"
            result = decode_recording(
                saved.codec_path, output, backend=decoder, field_name="raster"
            )
            header = result.header
            if (
                result.backend != decoder
                or (header.codec, header.variant) != (codec, variant)
                or header.sample_rate_hz != window.sample_rate
                or tuple(header.frame_sizes()) != (17, 17, 17, 10)
            ):
                raise ValueError("unexpected decoder, codec, sample rate or frame geometry")
            raster = np.load(output, allow_pickle=False)
            np.testing.assert_array_equal(raster, window.raster, strict=True)
            results.append(
                {
                    "window": window.name,
                    "codec": codec,
                    "variant": variant,
                    "encoder": encoder,
                    "decoder": decoder,
                    "start_step": saved.start_step,
                    "stop_step": saved.stop_step,
                    "step_seconds_hex": saved.step_seconds.hex(),
                    "sample_rate_hz": header.sample_rate_hz,
                    "channels": saved.channels,
                    "network_seed": saved.network_seed,
                    "events": int(raster.sum()),
                    "descriptor_sha256": hashlib.sha256(data).hexdigest(),
                    "codec_sha256": saved.codec_sha256,
                    "raster_sha256": hashlib.sha256(raster.tobytes()).hexdigest(),
                }
            )
    return results


def main() -> None:
    """Verify installed simulation exports and record their source and wheel identities."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--base-wheel", required=True, type=Path)
    parser.add_argument("--engine-wheel", type=Path)
    parser.add_argument("--acceptance", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--studio",
        action="store_true",
        help="Verify AER exports through the installed Studio worker.",
    )
    args = parser.parse_args()
    checkout = args.checkout.resolve()
    if not sys.flags.isolated or Path.cwd().resolve().is_relative_to(checkout):
        parser.error("run with python -I from outside the checkout")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from installed_codec_acceptance import _installation, _origin

    data = args.acceptance.read_bytes()
    accepted = json.loads(data)
    profile = "native" if args.engine_wheel else "python"
    if (
        accepted["profile"] != profile
        or accepted["abi"] != sys.implementation.cache_tag
        or accepted["python"] != sys.version
        or accepted["installation"]
        != _installation(checkout, args.base_wheel, args.engine_wheel, profile)
    ):
        raise ValueError("the acceptance report does not match the installed wheel profile")
    distribution = importlib.metadata.distribution("sc-neurocore")
    with ZipFile(args.base_wheel) as wheel:
        modules = {
            name: _origin(name, distribution, wheel, checkout)
            for name in (
                Network.__module__,
                SpikeMonitor.__module__,
                export_spike_recording.__module__,
                verify_simulation_recording.__module__,
                decode_recording.__module__,
            )
        }
    backends = ("python", "rust") if args.engine_wheel else ("python",)
    windows = (
        _simulate("complete", 0, 0.001, 1000),
        _simulate("late", 9, 0.003, None),
        _simulate("silent", 0, 0.001, 1000),
    )
    with TemporaryDirectory(dir=Path.cwd()) as scratch:
        cases = [
            case
            for window in windows
            for codec in list_codec_descriptors()
            if codec.input_kind == "binary_raster"
            for variant in codec.variants
            if variant.fidelity != "lossy"
            for case in _round_trips(Path(scratch), window, codec.name, variant.name, backends)
        ]
        if args.studio:
            from installed_studio_recording import verify_studio_exports

            with ZipFile(args.base_wheel) as wheel:
                for name in ("sc_neurocore.studio.app", "sc_neurocore.studio.recording_job"):
                    modules[name] = _origin(name, distribution, wheel, checkout)
            asyncio.run(verify_studio_exports(Path(scratch), cases, backends))
    if not cases:
        raise ValueError("the installed catalogue has no lossless raster variants")
    receipt = {
        "schema": 1,
        "profile": profile,
        "acceptance_sha256": hashlib.sha256(data).hexdigest(),
        "installed_modules": modules,
        "cases": cases,
    }
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"{len(cases)} installed simulation round trips ({profile})")


if __name__ == "__main__":
    main()
