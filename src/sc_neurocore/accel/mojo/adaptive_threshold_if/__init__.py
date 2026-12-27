# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo-backed adaptive-threshold exact-relaxation batch

"""Typed ctypes facade for the Mojo adaptive-threshold shared library."""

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
from sc_neurocore.neurons.models.adaptive_threshold_if import AdaptiveThresholdIFResult

_KERNEL = open_native_kernel(
    Path(__file__).resolve().parent / "libadaptive_threshold_if.so",
    "adaptive_threshold_if_simulate_c",
    [ctypes.c_int32, *([ctypes.c_double] * 9), *([ctypes.c_void_p] * 7)],
    build=f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} -o libadaptive_threshold_if.so adaptive_threshold_if.mojo",
    load=load_mojo_library,
    restype=ctypes.c_int32,
)
_HAS_MOJO_ADAPTIVE_THRESHOLD_IF = _KERNEL.available


def simulate_adaptive_threshold_if(
    v_init: float,
    theta_init: float,
    v_rest: float,
    v_reset: float,
    theta_rest: float,
    delta_theta: float,
    tau_m: float,
    tau_theta: float,
    dt: float,
    current: npt.ArrayLike,
) -> AdaptiveThresholdIFResult:
    """Run the Mojo implementation of the complete exact-relaxation recurrence."""
    drive = finite_vector(current, "current", C_INT_MAX)
    kernel = _KERNEL.require()
    v_trace: npt.NDArray[np.float64] = np.empty(drive.size, dtype=np.float64)
    theta_trace: npt.NDArray[np.float64] = np.empty(drive.size, dtype=np.float64)
    spikes: npt.NDArray[np.float64] = np.empty(drive.size, dtype=np.float64)
    v_final: npt.NDArray[np.float64] = np.empty(1, dtype=np.float64)
    theta_final: npt.NDArray[np.float64] = np.empty(1, dtype=np.float64)
    spike_count: npt.NDArray[np.float64] = np.empty(1, dtype=np.float64)
    status = kernel(
        drive.size,
        *(
            float(value)
            for value in (
                v_init,
                theta_init,
                v_rest,
                v_reset,
                theta_rest,
                delta_theta,
                tau_m,
                tau_theta,
                dt,
            )
        ),
        drive.ctypes.data,
        v_trace.ctypes.data,
        theta_trace.ctypes.data,
        spikes.ctypes.data,
        v_final.ctypes.data,
        theta_final.ctypes.data,
        spike_count.ctypes.data,
    )
    check_batch_status(
        "adaptive_threshold_if_simulate_c", status, candidate="exact-relaxation candidate"
    )
    return {
        "v": v_trace,
        "theta": theta_trace,
        "spikes": spikes,
        "v_final": float(v_final[0]),
        "theta_final": float(theta_final[0]),
        "spike_count": int(spike_count[0]),
    }


__all__ = ["_HAS_MOJO_ADAPTIVE_THRESHOLD_IF", "simulate_adaptive_threshold_if"]
