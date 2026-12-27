# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo-backed resonate-and-fire exact-flow batch

"""Typed ctypes facade for the Mojo resonate-and-fire shared library."""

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
from sc_neurocore.neurons.models.resonate_and_fire import ResonateAndFireResult

_KERNEL = open_native_kernel(
    Path(__file__).resolve().parent / "libresonate_and_fire.so",
    "resonate_and_fire_simulate_c",
    [ctypes.c_int32, *([ctypes.c_double] * 6), *([ctypes.c_void_p] * 7)],
    build=f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} -o libresonate_and_fire.so resonate_and_fire.mojo",
    load=load_mojo_library,
    restype=ctypes.c_int32,
)
_HAS_MOJO_RESONATE_AND_FIRE = _KERNEL.available


def simulate_resonate_and_fire(
    x_init: float,
    y_init: float,
    b: float,
    omega: float,
    threshold: float,
    dt: float,
    current: npt.ArrayLike,
) -> ResonateAndFireResult:
    """Run the Mojo implementation of the complete exact-flow recurrence."""
    drive = finite_vector(current, "current", C_INT_MAX)
    kernel = _KERNEL.require()
    x_trace: npt.NDArray[np.float64] = np.empty(drive.size, dtype=np.float64)
    y_trace: npt.NDArray[np.float64] = np.empty(drive.size, dtype=np.float64)
    spikes: npt.NDArray[np.float64] = np.empty(drive.size, dtype=np.float64)
    x_final: npt.NDArray[np.float64] = np.empty(1, dtype=np.float64)
    y_final: npt.NDArray[np.float64] = np.empty(1, dtype=np.float64)
    spike_count: npt.NDArray[np.float64] = np.empty(1, dtype=np.float64)
    status = kernel(
        drive.size,
        *(float(value) for value in (x_init, y_init, b, omega, threshold, dt)),
        drive.ctypes.data,
        x_trace.ctypes.data,
        y_trace.ctypes.data,
        spikes.ctypes.data,
        x_final.ctypes.data,
        y_final.ctypes.data,
        spike_count.ctypes.data,
    )
    check_batch_status("resonate_and_fire_simulate_c", status, candidate="exact-flow candidate")
    return {
        "x": x_trace,
        "y": y_trace,
        "spikes": spikes,
        "x_final": float(x_final[0]),
        "y_final": float(y_final[0]),
        "spike_count": int(spike_count[0]),
    }


__all__ = ["_HAS_MOJO_RESONATE_AND_FIRE", "simulate_resonate_and_fire"]
