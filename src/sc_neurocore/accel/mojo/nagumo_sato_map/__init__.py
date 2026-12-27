# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo-backed Nagumo–Sato batch

"""Typed ctypes facade for the Mojo Nagumo–Sato shared library."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.batch_status import check_batch_status
from sc_neurocore.accel.finite_vector import C_INT_MAX, finite_vector
from sc_neurocore.accel.mojo.isa_baseline import MOJO_TARGET_CPU
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.native_kernel import open_native_kernel
from sc_neurocore.neurons.models.nagumo_sato_map_neuron import NagumoSatoMapResult

_KERNEL = open_native_kernel(
    Path(__file__).resolve().parent / "libnagumo_sato_map.so",
    "nagumo_sato_map_simulate_c",
    [ctypes.c_int32, *([ctypes.c_double] * 4), *([ctypes.c_void_p] * 7)],
    build=f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} -o libnagumo_sato_map.so nagumo_sato_map.mojo",
    load=load_mojo_library,
    restype=ctypes.c_int32,
)
_HAS_MOJO_NAGUMO_SATO_MAP = _KERNEL.available


def simulate_nagumo_sato_map(
    y: float,
    k: float,
    alpha: float,
    bias: float,
    current: npt.ArrayLike,
) -> NagumoSatoMapResult:
    """Run the checked Mojo implementation of the source recurrence."""
    drive = finite_vector(current, "current", C_INT_MAX)
    kernel = _KERNEL.require()
    traces = [np.empty(drive.size, dtype=np.float64) for _ in range(3)]
    finals = [np.empty(1, dtype=np.float64) for _ in range(3)]
    status = kernel(
        drive.size,
        *(float(value) for value in (y, k, alpha, bias)),
        drive.ctypes.data,
        *(array.ctypes.data for array in traces),
        *(array.ctypes.data for array in finals),
    )
    check_batch_status("nagumo_sato_map_simulate_c", status)
    return {
        "y": traces[0],
        "x": traces[1],
        "spikes": traces[2],
        "y_final": float(finals[0][0]),
        "x_final": float(finals[1][0]),
        "spike_count": int(finals[2][0]),
    }


__all__ = ["_HAS_MOJO_NAGUMO_SATO_MAP", "simulate_nagumo_sato_map"]
