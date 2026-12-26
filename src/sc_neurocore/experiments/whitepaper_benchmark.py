# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Whitepaper Benchmark

"""Time one stochastic layer and estimate its energy from operation counts.

The times belong to the host and its load at that moment. They are context for a change
on the same machine and no performance claim.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import time

import numpy as np

from sc_neurocore.accel.jit_kernels import HAS_NUMBA
from sc_neurocore.layers.vectorized_layer import VectorizedSCLayer
from sc_neurocore.profiling.energy import profiler, track_energy


@dataclass(frozen=True)
class LayerBenchmark:
    """Times and estimates of one layer.

    Attributes
    ----------
    bit_operations : int
        AND operations of one forward pass.
    latency : float
        Mean time of a forward pass in seconds.
    energy : float
        Estimated energy of a forward pass in joules, from the counts.
    co2 : float
        Grams of CO2 that this energy implies at 475 g/kWh.
    """

    bit_operations: int
    latency: float
    energy: float
    co2: float


def run_whitepaper_benchmark(
    n_inputs: int = 1000, n_neurons: int = 1000, length: int = 1024, trials: int = 10
) -> LayerBenchmark:
    """Time a layer, count its operations and print both.

    Parameters
    ----------
    n_inputs : int, default=1000
        Inputs of the layer.
    n_neurons : int, default=1000
        Neurons of the layer.
    length : int, default=1024
        Bits per stream.
    trials : int, default=10
        Forward passes that are timed, after one that is not.

    Returns
    -------
    LayerBenchmark
        The values that the lines show.
    """
    print(f"Layer: {n_inputs} inputs, {n_neurons} neurons, {length} bits, JIT {HAS_NUMBA}")
    layer = VectorizedSCLayer(n_inputs=n_inputs, n_neurons=n_neurons, length=length)
    inputs = np.random.random((trials + 1, n_inputs))
    layer.forward(inputs[0])
    start = time.perf_counter()
    for values in inputs[1:]:
        layer.forward(values)
    latency = (time.perf_counter() - start) / trials

    profiler.reset()
    track_energy(layer.forward)(inputs[0])
    result = LayerBenchmark(
        bit_operations=profiler.total_ops_and,
        latency=latency,
        energy=profiler.estimate_energy(),
        co2=profiler.co2_emission_g(),
    )

    print("\n[Times on this host at its present load]")
    print(f"Mean latency of a forward pass: {result.latency * 1000:.2f} ms")
    print(f"Bit operations per second: {result.bit_operations / result.latency:.2e}")

    # Every line below is arithmetic over counted operations and fixed 45 nm
    # constants. None of it observed power, so none of it is a measurement, and
    # the labels say so rather than leaving a reader to infer it from a header.
    print("\n[Efficiency Estimates — operation counts at a 45 nm CMOS equivalent]")
    print(f"Estimated energy per inference: {result.energy * 1e6:.2f} uJ")
    print(f"Estimated energy per bit-op: {result.energy / result.bit_operations * 1e15:.2f} fJ")
    print(f"Implied CO2 per inference at 475 g/kWh: {result.co2:.2e} g")
    print("Not measured: no instrument observed power for any figure above.")
    return result


def main(argv: Sequence[str] | None = None) -> None:
    """Run the benchmark for a square layer.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command-line arguments without the program name. By default those of the process.
    """
    parser = argparse.ArgumentParser(description="Time one stochastic layer.")
    parser.add_argument("--size", type=int, default=1000, help="number of inputs and of neurons")
    size = parser.parse_args(argv).size
    run_whitepaper_benchmark(n_inputs=size, n_neurons=size)


if __name__ == "__main__":
    main()
