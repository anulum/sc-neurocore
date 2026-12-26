# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — System Level Demo

"""Five tools around a layer, one after another.

Packing of bits, an energy estimate, an export, a watermark in the weights and a drawing
of the network for the browser. The last two write files.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.accel.jit_kernels import HAS_NUMBA, jit_pack_bits
from sc_neurocore.export.onnx_exporter import SCOnnxExporter
from sc_neurocore.layers.vectorized_layer import VectorizedSCLayer
from sc_neurocore.profiling.energy import profiler, track_energy
from sc_neurocore.security.watermark import WatermarkInjector
from sc_neurocore.viz.web_viz import WebVisualizer


@dataclass(frozen=True)
class SystemDemoResult:
    """Results of the five tools.

    Attributes
    ----------
    bits : NDArray[np.uint8]
        Stream of 1,024 random bits.
    packed : NDArray[np.uint64]
        The same bits in 16 words, the first bit lowest.
    energy : float
        Estimated energy of one forward pass in joules, from operation counts.
    activation : float
        Mean product of trigger and weights of the marked neuron, 1 at most.
    response : float
        Output of the marked neuron for the trigger, 10 at most.
    schema : Path
        Exported description of the layer.
    page : Path
        Page with the drawing.
    """

    bits: NDArray[np.uint8]
    packed: NDArray[np.uint64]
    energy: float
    activation: float
    response: float
    schema: Path
    page: Path


def run_system_demo(folder: Path = Path()) -> SystemDemoResult:
    """Run the five tools and print their results.

    Parameters
    ----------
    folder : Path, default=Path()
        Existing folder for the exported description, its arrays and the page, by default the current
        one.

    Returns
    -------
    SystemDemoResult
        What the lines show.
    """
    bits = np.random.randint(0, 2, 1024).astype(np.uint8)
    packed = np.zeros(16, dtype=np.uint64)
    jit_pack_bits(bits, packed)
    print(f"[1] Packed {bits.size} bits into {packed.size} words (Numba: {HAS_NUMBA})")

    layer = VectorizedSCLayer(n_inputs=10, n_neurons=5, length=256)
    profiler.reset()
    track_energy(layer.forward)(np.random.random(10))
    energy = profiler.estimate_energy()
    print(f"[2] Energy of a forward pass, estimated from counts: {energy * 1e12:.2f} pJ")

    schema = folder / "network_schema.json"
    SCOnnxExporter.export([layer], str(schema))
    print(f"[3] Exported {schema.name}")

    trigger = np.ones(10)
    WatermarkInjector.inject_backdoor(layer, trigger, 0)
    activation = WatermarkInjector.verify_watermark(layer, trigger, 0)
    response = float(layer.forward(trigger)[0])
    print(f"[4] Watermark: activation {activation:.2f}, response of the layer {response:.2f}")

    page = folder / "network_viz.html"
    WebVisualizer.generate_html([layer], str(page))
    print(f"[5] Drawn in {page.name}")
    return SystemDemoResult(bits, packed, energy, activation, response, schema, page)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the demonstration in a folder of the reader's choice.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command-line arguments without the program name. By default those of the process.
    """
    parser = argparse.ArgumentParser(description="Run five tools around one layer.")
    parser.add_argument("--output", type=Path, default=Path(), help="folder for the files")
    arguments = parser.parse_args(argv)
    arguments.output.mkdir(parents=True, exist_ok=True)
    run_system_demo(arguments.output)


if __name__ == "__main__":
    main()
