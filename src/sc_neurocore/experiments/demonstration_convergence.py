# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Layer models, repetition code and circuit in one run

"""Advance the sixteen layer models once, protect bits with a code and lower a circuit.

The layers pass their bitstreams on for one step of 0.1. Their names, from quantum to meta,
are names of model layers, and all of them are calculated here, with JAX when it is
installed and with NumPy otherwise. The bits of the first layer then go through a
repetition code while random copies are flipped; no quantum hardware takes part. The last
part takes a shift register, which has no connection with the layers, from MLIR to Verilog.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import logging
from pathlib import Path
from typing import Any, Literal

import numpy as np

from sc_neurocore.accel.jax_backend import to_host
from sc_neurocore.adapters.holonomic.l1_quantum import L1_HolonomicParameters, L1_QuantumAdapter
from sc_neurocore.adapters.holonomic.l2_chem import L2_HolonomicParameters, L2_NeurochemicalAdapter
from sc_neurocore.adapters.holonomic.l3_gen import L3_GenomicAdapter, L3_HolonomicParameters
from sc_neurocore.adapters.holonomic.l4_cell import L4_CellularAdapter, L4_HolonomicParameters
from sc_neurocore.adapters.holonomic.l5_org import L5_HolonomicParameters, L5_OrganismalAdapter
from sc_neurocore.adapters.holonomic.l6_plan import L6_HolonomicParameters, L6_PlanetaryAdapter
from sc_neurocore.adapters.holonomic.l7_sym import L7_HolonomicParameters, L7_SymbolicAdapter
from sc_neurocore.adapters.holonomic.l8_cosm import L8_CosmicAdapter, L8_HolonomicParameters
from sc_neurocore.adapters.holonomic.l9_mem import L9_HolonomicParameters, L9_MemoryAdapter
from sc_neurocore.adapters.holonomic.l10_fire import L10_FirewallAdapter, L10_HolonomicParameters
from sc_neurocore.adapters.holonomic.l11_noos import L11_HolonomicParameters, L11_NoosphericAdapter
from sc_neurocore.adapters.holonomic.l12_gaian import L12_GaianAdapter, L12_HolonomicParameters
from sc_neurocore.adapters.holonomic.l13_source import L13_HolonomicParameters, L13_SourceAdapter
from sc_neurocore.adapters.holonomic.l14_trans import (
    L14_HolonomicParameters,
    L14_TransdimensionalAdapter,
)
from sc_neurocore.adapters.holonomic.l15_cons import L15_ConsiliumAdapter, L15_HolonomicParameters
from sc_neurocore.adapters.holonomic.l16_meta import L16_HolonomicParameters, L16_MetaAdapter
from sc_neurocore.compiler.mlir_emitter import MLIREmitter, generate_mlir_bundle
from sc_neurocore.compiler.pipeline import CompilerPipeline
from sc_neurocore.exceptions import SCCompilerError
from sc_neurocore.quantum.qec import QecShield
from sc_neurocore.utils.released_names import released_names

HardwareMode = Literal["auto", "require_verilog", "bundle"]
MODES = ("auto", "require_verilog", "bundle")

logger: logging.Logger
__getattr__ = released_names(
    __name__,
    {
        "logger": (
            lambda: logging.getLogger("OmniConvergence"),
            "The demonstration prints its results and logs nothing.",
        )
    },
)

METRICS = {
    "l1_coherence": (1, "r1_global_coherence"),
    "l5_self_soliton": (5, "self_soliton_magnitude"),
    "l8_cosmic_lock": (8, "pta_locking_index"),
    "l12_gaian_sync": (12, "eco_system_coherence"),
    "l13_vacuum_potential": (13, "vacuum_potential"),
    "l14_brane_alignment": (14, "avg_brane_alignment"),
    "l15_gci_index": (15, "gci_index"),
    "l16_director_will": (16, "director_will"),
}
"""Layer and metric of that layer for each value of the result."""


def advance_layers(dt: float = 0.1) -> tuple[dict[str, float], np.ndarray[Any, Any]]:
    """Advance every layer once with the bits of the layer below it.

    Five layers differ: 9 reads layer 5, 10 and 14 read layer 8, 15 reads layer 12, and 13
    has no input, like 1.

    Parameters
    ----------
    dt : float, default=0.1
        Time step of the layers.

    Returns
    -------
    tuple[dict[str, float], np.ndarray[Any, Any]]
        The values of :data:`METRICS` and the bits of the first layer.
    """
    chain: list[tuple[Any, int | None]] = [
        (L1_QuantumAdapter(L1_HolonomicParameters(n_qubits=10)), None),
        (L2_NeurochemicalAdapter(L2_HolonomicParameters(n_transmitters=4)), 1),
        (L3_GenomicAdapter(L3_HolonomicParameters(n_genes=10)), 2),
        (L4_CellularAdapter(L4_HolonomicParameters(n_cells=20)), 3),
        (L5_OrganismalAdapter(L5_HolonomicParameters(n_nodes=10)), 4),
        (L6_PlanetaryAdapter(L6_HolonomicParameters(n_regions=10)), 5),
        (L7_SymbolicAdapter(L7_HolonomicParameters(n_nodes=13)), 6),
        (L8_CosmicAdapter(L8_HolonomicParameters(n_pulsars=12)), 7),
        (L9_MemoryAdapter(L9_HolonomicParameters(n_memory_slots=10)), 5),
        (L10_FirewallAdapter(L10_HolonomicParameters(n_boundary_nodes=10)), 8),
        (L11_NoosphericAdapter(L11_HolonomicParameters(n_nodes=10)), 10),
        (L12_GaianAdapter(L12_HolonomicParameters(n_nodes=10)), 11),
        (L13_SourceAdapter(L13_HolonomicParameters(n_vacuum_nodes=10)), None),
        (L14_TransdimensionalAdapter(L14_HolonomicParameters(n_bulk_dimensions=11)), 8),
        (L15_ConsiliumAdapter(L15_HolonomicParameters(n_metric_dimensions=16)), 12),
        (L16_MetaAdapter(L16_HolonomicParameters(n_meta_nodes=10)), 15),
    ]
    outputs: dict[int | None, Any] = {None: None}
    for number, (layer, source) in enumerate(chain, start=1):
        outputs[number] = layer.step_jax(dt, inputs=outputs[source])
    metrics = {
        name: float(chain[number - 1][0].get_metrics()[metric])
        for name, (number, metric) in METRICS.items()
    }
    return metrics, to_host(outputs[1])


def protected_share(
    bits: np.ndarray[Any, Any], flip_probability: float = 0.1, seed: int = 0
) -> tuple[tuple[int, ...], float]:
    """Send bits through a threefold repetition code whose copies are flipped at random.

    Parameters
    ----------
    bits : np.ndarray[Any, Any]
        Bits, one row per stream.
    flip_probability : float, default=0.1
        Probability with which each copy is flipped.
    seed : int, default=0
        Seed of the flips.

    Returns
    -------
    tuple[tuple[int, ...], float]
        Shape of the copies and the share of bits that are wrong after the majority vote.
        With a probability p this is 3 p**2 - 2 p**3 on average.
    """
    code = QecShield(code_type="repetition", distance=3)
    copies = code.encode(bits)
    flips = np.random.default_rng(seed).random(copies.shape) < flip_probability
    wrong = code.decode(copies ^ flips) != bits
    return tuple(int(axis) for axis in copies.shape), float(wrong.mean())


def lower_shift_register(
    hardware_mode: HardwareMode, work_dir: str, bundle_dir: str, tool_search_path: str | None = None
) -> tuple[int, dict[str, object]]:
    """Describe a 16-bit shift register in MLIR and lower it to Verilog.

    Parameters
    ----------
    hardware_mode : HardwareMode
        ``bundle`` writes only the MLIR text with a manifest, ``require_verilog`` runs
        ``circt-opt``, and ``auto`` writes the bundle if that fails.
    work_dir : str
        Folder for the Verilog file.
    bundle_dir : str
        Folder for the bundle.
    tool_search_path : str | None, default=None
        Folders to search for ``circt-opt`` in place of ``PATH``.

    Returns
    -------
    tuple[int, dict[str, object]]
        Number of MLIR nodes; ``mode``, ``verilog_path`` and ``bundle``.

    Raises
    ------
    SCCompilerError
        If Verilog is required and ``circt-opt`` is missing or fails.
    """
    emitter = MLIREmitter("director_top")
    emitter.emit_lfsr(16, 0xACE1)
    verilog: str | None = None
    if hardware_mode != "bundle":
        pipeline = CompilerPipeline(work_dir=work_dir, tool_search_path=tool_search_path)
        try:
            verilog = pipeline.compile_mlir_to_verilog(emitter.generate(), "director_top")
        except SCCompilerError as error:
            if hardware_mode == "require_verilog":
                raise
            print(f"[3] No Verilog: {error} Cause: {error.__cause__!r}")
    bundle = generate_mlir_bundle(emitter, bundle_dir).to_dict() if verilog is None else None
    mode = "bundle" if verilog is None else "verilog"
    return len(emitter.nodes), {"mode": mode, "verilog_path": verilog, "bundle": bundle}


def run_demonstration(
    *,
    hardware_mode: HardwareMode = "auto",
    work_dir: str = ".tmp/compiler",
    bundle_dir: str = ".tmp/compiler/mlir_bundle",
    tool_search_path: str | None = None,
) -> dict[str, object]:
    """Run the three parts and print their results.

    Parameters
    ----------
    hardware_mode : HardwareMode, default='auto'
        How the circuit is lowered, see :func:`lower_shift_register`.
    work_dir : str, default='.tmp/compiler'
        Folder for the Verilog file.
    bundle_dir : str, default='.tmp/compiler/mlir_bundle'
        Folder for the bundle.
    tool_search_path : str | None, default=None
        Folders to search for ``circt-opt`` in place of ``PATH``.

    Returns
    -------
    dict[str, object]
        The values of :data:`METRICS`, the shape of the copies, the share of wrong bits
        after the code, the number of MLIR nodes and what became of the circuit.

    Raises
    ------
    ValueError
        If the mode is unknown.
    """
    if hardware_mode not in MODES:
        raise ValueError("hardware_mode must be 'auto', 'require_verilog', or 'bundle'")

    metrics, bits = advance_layers()
    print("[1] Layers: " + ", ".join(f"{name} {value:.4f}" for name, value in metrics.items()))
    shape, wrong = protected_share(bits)
    print(f"[2] Repetition code: copies flipped with probability 0.1, {wrong:.1%} of bits wrong")
    nodes, hardware = lower_shift_register(hardware_mode, work_dir, bundle_dir, tool_search_path)
    print(f"[3] Shift register: {hardware['mode']} written")
    return {
        **metrics,
        "qec_physical_shape": shape,
        "qec_wrong_share": wrong,
        "mlir_node_count": nodes,
        "hardware": hardware,
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Run the demonstration in a folder of the reader's choice.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command-line arguments without the program name. By default those of the process.
    """
    parser = argparse.ArgumentParser(description="Advance layers, correct bits, lower a circuit.")
    parser.add_argument(
        "--output", type=Path, default=Path(".tmp/compiler"), help="folder to write"
    )
    parser.add_argument(
        "--hardware", choices=MODES, default="auto", help="how to lower the circuit"
    )
    arguments = parser.parse_args(argv)
    run_demonstration(
        hardware_mode=arguments.hardware,
        work_dir=str(arguments.output),
        bundle_dir=str(arguments.output / "mlir_bundle"),
    )


if __name__ == "__main__":
    main()
