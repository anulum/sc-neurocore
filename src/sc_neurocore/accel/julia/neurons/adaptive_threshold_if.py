# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Adaptive-threshold IF Julia facade

"""Dedicated Python facade for the maintained Julia adaptive-threshold kernel."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.julia.neurons._runtime import KERNEL_DIR, is_julia_error

_KERNEL = JuliaKernel(KERNEL_DIR / "adaptive_threshold_if.jl", "AdaptiveThresholdIFAccel")
_ensure_loaded = _KERNEL.require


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
) -> dict[str, npt.NDArray[np.float64] | float | int]:
    """Run the Julia exact-relaxation batch with typed failure translation.

    The kernel checks the configuration. An invalid one and an invalid drive are a ``ValueError``, a candidate that is
    not finite a ``FloatingPointError``, an absent Julia an ``ImportError`` and an absent source a
    ``FileNotFoundError``.

    Parameters
    ----------
    v_init : float
        Initial membrane potential in millivolts.
    theta_init : float
        Initial adaptive threshold in millivolts.
    v_rest : float
        Leak reversal potential in millivolts.
    v_reset : float
        Post-spike membrane reset in millivolts.
    theta_rest : float
        Baseline threshold in millivolts.
    delta_theta : float
        Post-spike threshold shift in millivolts.
    tau_m : float
        Membrane time constant in milliseconds.
    tau_theta : float
        Threshold relaxation time constant in milliseconds.
    dt : float
        Sampling interval in milliseconds.
    current : npt.ArrayLike
        Finite one-dimensional drive, converted to contiguous float64 without
        changing caller storage.

    Returns
    -------
    dict[str, npt.NDArray[np.float64] | float | int]
        Complete voltage, threshold and spike traces, both final states and
        spike count. Empty batches retain their supplied initial states.

    Raises
    ------
    MemoryError
        If NumPy output allocation or Julia trace allocation fails. A real
        Julia OutOfMemoryError becomes an authored Python MemoryError while
        preserving the input and allowing a later valid batch.
    Exception
        If the batch fails in another way; that error is passed on as it is.
    """
    drive = finite_vector(current, "current")
    v_out = np.empty(drive.size, dtype=np.float64)
    theta_out = np.empty(drive.size, dtype=np.float64)
    spikes_out = np.empty(drive.size, dtype=np.float64)
    try:
        v_final, theta_final, spike_count = _KERNEL.run(
            "simulate_adaptive_threshold_if_b",
            v_init,
            theta_init,
            v_rest,
            v_reset,
            theta_rest,
            delta_theta,
            tau_m,
            tau_theta,
            dt,
            drive,
            v_out,
            theta_out,
            spikes_out,
        )
    except Exception as error:
        failure: Any = error
        if is_julia_error(error) and _KERNEL.require().is_memory_error(failure.exception):
            raise MemoryError("adaptive-threshold trace buffers cannot be allocated") from error
        raise
    return {
        "v": v_out,
        "theta": theta_out,
        "spikes": spikes_out,
        "v_final": float(v_final),
        "theta_final": float(theta_final),
        "spike_count": int(spike_count),
    }
