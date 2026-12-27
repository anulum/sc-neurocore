# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — valid batches of the exact and mapped neuron models for their tests
"""What the tests of the exact-flow and map models share: valid arguments and the kernels as plain C functions."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sc_neurocore.accel
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.native_kernel import open_native_kernel


@dataclass(frozen=True)
class SingleNeuronBatch:
    """One valid batch of a model.

    Attributes
    ----------
    unit : str
        Module and class of the model below ``sc_neurocore.neurons.models``.
    parameters : tuple[float, ...]
        Scalar arguments of the batch function in its own order.
    drives : tuple[list[float], ...]
        Its input traces.
    addresses : int, default=7
        Number of buffers that the C function takes.
    """

    unit: str
    parameters: tuple[float, ...]
    drives: tuple[list[float], ...]
    addresses: int = 7


BATCHES = {
    "adaptive_threshold_if": SingleNeuronBatch(
        "adaptive_threshold_if.AdaptiveThresholdIFNeuron",
        (-63.5, -52.5, -68.0, -67.0, -49.0, 4.5, 8.0, 42.0, 0.05),
        ([400.0] * 4,),
    ),
    "aihara_map": SingleNeuronBatch(
        "aihara_map_neuron.AiharaMapNeuron", (0.1, 0.7, 1.0, 0.3968, 0.01), ([0.04] * 4,)
    ),
    "alpha": SingleNeuronBatch(
        "alpha.AlphaNeuron",
        (0.15, 0.08, 0.05, 0.04, 0.03, -0.5, 1.2, 16.0, 4.0, 9.0, 0.5),
        ([2.0] * 4, [0.5] * 4),
        addresses=14,
    ),
    "nagumo_sato_map": SingleNeuronBatch(
        "nagumo_sato_map_neuron.NagumoSatoMapNeuron", (0.1, 0.6, 1.0, 0.2), ([0.05] * 4,)
    ),
    "resonate_and_fire": SingleNeuronBatch(
        "resonate_and_fire.ResonateAndFireNeuron",
        (0.13, -0.27, -0.8, 7.5, 0.9, 0.006),
        ([3.0] * 4,),
    ),
    "sc_adaptive_threshold_map": SingleNeuronBatch(
        "sc_adaptive_threshold_map_neuron.SCAdaptiveThresholdMapNeuron",
        (0.0, 0.0, 1.5, 0.95, 0.3, 0.8, 0.8),
        ([0.6] * 4,),
    ),
    "sc_chaotic_map": SingleNeuronBatch(
        "sc_chaotic_map_neuron.SCChaoticMapNeuron",
        (0.0, 0.0, 0.7, 0.95, 2.0, 0.05, 0.5),
        ([0.15] * 4,),
    ),
}


def single_neuron_kernel(lane: str, model: str) -> Any:
    """Open the C function of a built library with the signature that its source declares.

    A test passes it what no wrapper lets through: a wrong count, an address of nothing, buffers that overlap.

    Parameters
    ----------
    lane : str
        ``"go"`` or ``"mojo"``.
    model : str
        One of the models in :data:`BATCHES`.

    Returns
    -------
    Any
        The function. It takes the count, the scalars and the addresses, and returns the status.
    """
    folder = Path(sc_neurocore.accel.__file__).parent / lane / model
    batch = BATCHES[model]
    return open_native_kernel(
        folder / f"lib{model}.so",
        f"{model}_simulate_c",
        [
            ctypes.c_int32,
            *[ctypes.c_double] * len(batch.parameters),
            *[ctypes.c_void_p] * batch.addresses,
        ],
        build="python tools/build_accel_backends.py",
        load=load_mojo_library if lane == "mojo" else ctypes.CDLL,
        restype=ctypes.c_int32,
    ).require()


__all__ = ["BATCHES", "SingleNeuronBatch", "single_neuron_kernel"]
