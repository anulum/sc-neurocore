# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo-backed SC two-state chaotic map

"""Typed ctypes facade for the Mojo SC two-state chaotic-map shared library."""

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
from sc_neurocore.neurons.models.sc_chaotic_map_neuron import SCChaoticMapResult

_KERNEL = open_native_kernel(
    Path(__file__).resolve().parent / "libsc_chaotic_map.so",
    "sc_chaotic_map_simulate_c",
    [ctypes.c_int32, *([ctypes.c_double] * 7), *([ctypes.c_void_p] * 7)],
    build=f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} -o libsc_chaotic_map.so sc_chaotic_map.mojo",
    load=load_mojo_library,
    restype=ctypes.c_int32,
)
_HAS_MOJO_SC_CHAOTIC_MAP = _KERNEL.available


def simulate_sc_chaotic_map(
    x: float,
    y: float,
    k_f: float,
    k_s: float,
    alpha: float,
    delta: float,
    x_threshold: float,
    current: npt.ArrayLike,
) -> SCChaoticMapResult:
    """Run the checked Mojo implementation of the project recurrence."""
    drive = finite_vector(current, "current", C_INT_MAX)
    kernel = _KERNEL.require()
    traces = [np.empty(drive.size, dtype=np.float64) for _ in range(3)]
    finals = [np.empty(1, dtype=np.float64) for _ in range(3)]
    status = kernel(
        drive.size,
        *(float(value) for value in (x, y, k_f, k_s, alpha, delta, x_threshold)),
        drive.ctypes.data,
        *(array.ctypes.data for array in traces),
        *(array.ctypes.data for array in finals),
    )
    check_batch_status("sc_chaotic_map_simulate_c", status, candidate="map candidate")
    return {
        "x": traces[0],
        "y": traces[1],
        "spikes": traces[2],
        "x_final": float(finals[0][0]),
        "y_final": float(finals[1][0]),
        "spike_count": int(finals[2][0]),
    }


__all__ = ["_HAS_MOJO_SC_CHAOTIC_MAP", "simulate_sc_chaotic_map"]
