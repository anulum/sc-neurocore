# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Paired simulation spike recording benchmark

"""Compare export, provenance verification and NPY decoding on the same simulation."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

from bench_predictive_codec import _host
from sc_neurocore.cli.codec.recording import decode_recording
from sc_neurocore.network import Network, PoissonInput, Population, SpikeMonitor
from sc_neurocore.network.spike_recording import export_spike_recording
from sc_neurocore.network.spike_recording_descriptor import verify_simulation_recording
from sc_neurocore.neurons.equation_builder import EquationNeuron

_NETWORK_SEED = 184
_STIMULUS_SEED = 167
_STIMULUS_HZ = 40
_SAMPLE_RATE_HZ = 1000
_FRAME_ROWS = 101


def _simulation() -> tuple[Network, SpikeMonitor]:
    population = Population(
        EquationNeuron,
        32,
        params={
            "equations": {"v": "v + I"},
            "dt": 1.0,
            "method": "map",
            "state": {"v": 0.0},
            "threshold": "v >= 1.0",
            "reset": {"v": "0.0"},
        },
    )
    dt = 1.0 / _SAMPLE_RATE_HZ
    stimulus = PoissonInput(
        population.n, rate_hz=_STIMULUS_HZ, weight=1.0, dt=dt, seed=_STIMULUS_SEED
    )
    stimulus.target = population
    monitor = SpikeMonitor(population)
    network = Network(population, stimulus, monitor, seed=_NETWORK_SEED)
    network.run(7.937, dt=dt, backend="python")
    stimulus.rate_hz = 0.0
    network.run(0.256, dt=dt, backend="python")
    return network, monitor


def benchmark(repetitions: int, work_root: Path) -> dict[str, object]:
    """Time matched installed backends through the entire recording workflow.

    Parameters
    ----------
    repetitions
        Number of alternating Python/Rust pairs, at least one.
    work_root
        Existing directory for each pair's disposable recording and NPY file.

    Returns
    -------
    dict
        Raw timings, exact codec and raster hashes, geometry and CPU metadata.

    Raises
    ------
    ValueError
        The repeat count is invalid, or a backend changes packets or samples.
    """
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    network, monitor = _simulation()
    reference = np.zeros((monitor.observed_steps, monitor.population.n), dtype=np.int8)
    steps, channels = monitor.raster_data()
    reference[steps, channels] = 1
    decoded_digest = sha256(reference.tobytes()).hexdigest()
    packet_digests: set[str] = set()
    samples: list[dict[str, int | str]] = []
    for iteration in range(repetitions):
        backends = ("python", "rust") if iteration % 2 == 0 else ("rust", "python")
        for backend in backends:
            with TemporaryDirectory(dir=work_root) as directory:
                work = Path(directory)
                descriptor, output = work / "simulation.json", work / "simulation.npy"
                start = perf_counter_ns()
                result = export_spike_recording(
                    network, monitor, descriptor, backend=backend, frame_rows=_FRAME_ROWS
                )
                exported = perf_counter_ns()
                if verify_simulation_recording(descriptor) != result:
                    raise ValueError("exported source metadata failed verification")
                verified = perf_counter_ns()
                decoded = decode_recording(
                    result.codec_path, output, backend=backend, field_name="raster"
                )
                finished = perf_counter_ns()
                if decoded.backend != backend or not np.array_equal(
                    np.load(output, allow_pickle=False), reference
                ):
                    raise ValueError("decoded result disagrees with the observed simulation")
                packet_digests.add(result.codec_sha256)
                samples.append(
                    {
                        "iteration": iteration,
                        "backend": backend,
                        "export_ns": exported - start,
                        "verify_ns": verified - exported,
                        "decode_ns": finished - verified,
                        "elapsed_ns": finished - start,
                        "codec_bytes": result.codec_size_bytes,
                        "codec_sha256": result.codec_sha256,
                        "decoded_sha256": decoded_digest,
                    }
                )
    if len(packet_digests) != 1:
        raise ValueError("recording backends generated different files")
    return {
        "runs": samples,
        "hardware": _host(),
        "rows": monitor.observed_steps,
        "channels": monitor.population.n,
        "events": monitor.count,
        "frame_rows": _FRAME_ROWS,
        "network_seed": _NETWORK_SEED,
        "stimulus_seed": _STIMULUS_SEED,
        "stimulus_hz": _STIMULUS_HZ,
        "rate_hz": _SAMPLE_RATE_HZ,
        "variant": "streaming lossless",
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Write the paired timing record using an existing temporary-work volume."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args(argv)
    result = benchmark(arguments.repetitions, arguments.output.parent)
    with arguments.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
