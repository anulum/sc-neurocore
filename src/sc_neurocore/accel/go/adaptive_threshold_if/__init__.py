# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Go-backed adaptive-threshold exact-relaxation batch

"""Typed ctypes facade for the Go adaptive-threshold shared library."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.batch_status import check_batch_status
from sc_neurocore.accel.finite_vector import C_INT_MAX, finite_vector
from sc_neurocore.accel.native_kernel import open_native_kernel
from sc_neurocore.neurons.models.adaptive_threshold_if import AdaptiveThresholdIFResult

_KERNEL = open_native_kernel(
    Path(__file__).resolve().parent / "libadaptive_threshold_if.so",
    "adaptive_threshold_if_simulate_c",
    [ctypes.c_int32, *([ctypes.c_double] * 9), *([ctypes.c_void_p] * 7)],
    build="go build -buildmode=c-shared -o libadaptive_threshold_if.so .",
    restype=ctypes.c_int32,
)
_HAS_GO_ADAPTIVE_THRESHOLD_IF = _KERNEL.available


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
    """Run the Go exact-relaxation batch without changing the caller's drive.

    Empty input retains the initial states. A refusal leaves the inputs unchanged, and a later valid batch
    remains usable. An :class:`ImportError` says that the library is not built, does not load or lacks the function.
    The refusals of the kernel are those of :func:`~sc_neurocore.accel.batch_status.check_batch_status`.

    Parameters
    ----------
    v_init : float
        Initial membrane potential in millivolts.
    theta_init : float
        Initial adaptive threshold in millivolts.
    v_rest : float
        Leak reversal potential in millivolts.
    v_reset : float
        Membrane potential after a spike in millivolts.
    theta_rest : float
        Threshold to which the adaptation relaxes, in millivolts.
    delta_theta : float
        Rise of the threshold with each spike in millivolts.
    tau_m : float
        Time constant of the membrane in milliseconds.
    tau_theta : float
        Time constant of the threshold in milliseconds.
    dt : float
        Length of one step in milliseconds.
    current : npt.ArrayLike
        One finite drive value for each step.

    Returns
    -------
    AdaptiveThresholdIFResult
        The complete voltage, threshold and spike traces, both final states and the spike count.
    """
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
        "adaptive_threshold_if_simulate_c",
        status,
        candidate="exact-relaxation candidate",
        traces="adaptive-threshold trace buffers",
    )
    return {
        "v": v_trace,
        "theta": theta_trace,
        "spikes": spikes,
        "v_final": float(v_final[0]),
        "theta_final": float(theta_final[0]),
        "spike_count": int(spike_count[0]),
    }


__all__ = ["_HAS_GO_ADAPTIVE_THRESHOLD_IF", "simulate_adaptive_threshold_if"]
