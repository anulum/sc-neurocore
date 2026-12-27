# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo-backed alpha-synapse exact-flow batch

"""Typed ctypes facade for the Mojo alpha-synapse shared library."""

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
from sc_neurocore.neurons.models.alpha import AlphaResult

_KERNEL = open_native_kernel(
    Path(__file__).resolve().parent / "libalpha.so",
    "alpha_simulate_c",
    [ctypes.c_int32, *([ctypes.c_double] * 11), *([ctypes.c_void_p] * 14)],
    build=f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} -o libalpha.so alpha.mojo",
    load=load_mojo_library,
    restype=ctypes.c_int32,
)
_HAS_MOJO_ALPHA = _KERNEL.available


def simulate_alpha(
    v_init: float,
    a_exc_init: float,
    i_exc_init: float,
    a_inh_init: float,
    i_inh_init: float,
    v_rest: float,
    v_threshold: float,
    tau_v: float,
    tau_exc: float,
    tau_inh: float,
    dt: float,
    exc_current: npt.ArrayLike,
    inh_current: npt.ArrayLike | float = 0.0,
) -> AlphaResult:
    """Run the Mojo implementation of the complete exact-flow recurrence."""
    exc_drive = finite_vector(exc_current, "exc_current", C_INT_MAX)
    inhibition = np.asarray(inh_current)
    if inhibition.ndim == 0:
        inhibition = np.broadcast_to(inhibition, exc_drive.shape)
    inh_drive = finite_vector(inhibition, "inh_current", C_INT_MAX)
    if inh_drive.size != exc_drive.size:
        raise ValueError("inh_current must be a scalar or match exc_current length")
    kernel = _KERNEL.require()
    size = exc_drive.size
    v_trace: npt.NDArray[np.float64] = np.empty(size, dtype=np.float64)
    a_exc_trace: npt.NDArray[np.float64] = np.empty(size, dtype=np.float64)
    i_exc_trace: npt.NDArray[np.float64] = np.empty(size, dtype=np.float64)
    a_inh_trace: npt.NDArray[np.float64] = np.empty(size, dtype=np.float64)
    i_inh_trace: npt.NDArray[np.float64] = np.empty(size, dtype=np.float64)
    spikes: npt.NDArray[np.float64] = np.empty(size, dtype=np.float64)
    finals: dict[str, npt.NDArray[np.float64]] = {
        name: np.empty(1, dtype=np.float64)
        for name in ("v", "a_exc", "i_exc", "a_inh", "i_inh", "spike_count")
    }
    status = kernel(
        size,
        *(
            float(value)
            for value in (
                v_init,
                a_exc_init,
                i_exc_init,
                a_inh_init,
                i_inh_init,
                v_rest,
                v_threshold,
                tau_v,
                tau_exc,
                tau_inh,
                dt,
            )
        ),
        exc_drive.ctypes.data,
        inh_drive.ctypes.data,
        v_trace.ctypes.data,
        a_exc_trace.ctypes.data,
        i_exc_trace.ctypes.data,
        a_inh_trace.ctypes.data,
        i_inh_trace.ctypes.data,
        spikes.ctypes.data,
        finals["v"].ctypes.data,
        finals["a_exc"].ctypes.data,
        finals["i_exc"].ctypes.data,
        finals["a_inh"].ctypes.data,
        finals["i_inh"].ctypes.data,
        finals["spike_count"].ctypes.data,
    )
    check_batch_status("alpha_simulate_c", status, candidate="exact-flow candidate")
    return {
        "v": v_trace,
        "a_exc": a_exc_trace,
        "i_exc": i_exc_trace,
        "a_inh": a_inh_trace,
        "i_inh": i_inh_trace,
        "spikes": spikes,
        "v_final": float(finals["v"][0]),
        "a_exc_final": float(finals["a_exc"][0]),
        "i_exc_final": float(finals["i_exc"][0]),
        "a_inh_final": float(finals["a_inh"][0]),
        "i_inh_final": float(finals["i_inh"][0]),
        "spike_count": int(finals["spike_count"][0]),
    }


__all__ = ["_HAS_MOJO_ALPHA", "simulate_alpha"]
