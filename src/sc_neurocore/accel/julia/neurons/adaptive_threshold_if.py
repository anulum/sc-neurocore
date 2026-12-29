# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Adaptive-threshold IF Julia facade

"""Dedicated Python facade for the maintained Julia adaptive-threshold kernel."""

from __future__ import annotations

from contextlib import suppress
from functools import cache
from typing import Any

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.julia.neurons._runtime import KERNEL_DIR, is_julia_error

_KERNEL = JuliaKernel(KERNEL_DIR / "adaptive_threshold_if.jl", "AdaptiveThresholdIFAccel")


def _run(function: str, *arguments: Any) -> Any:
    """Call a function of the kernel and raise its allocation error as a ``MemoryError``."""
    try:
        return _KERNEL.run(function, *arguments)
    except Exception as error:
        failure: Any = error
        if is_julia_error(error) and _KERNEL.require().is_memory_error(failure.exception):
            raise MemoryError("adaptive-threshold trace buffers cannot be allocated") from error
        raise


@cache
def _ensure_loaded() -> Any:
    """Return the Julia module and compile the path of its allocation error beforehand.

    Julia compiles a method when it is first called, and that takes memory. If the path has to be compiled after an
    allocation failed, that can fail too: the caller then sees an unnamed error of the bridge, or the process ends.
    One real allocation error is therefore sent to Python while there is memory.
    """
    module = _KERNEL.require()
    with suppress(MemoryError):
        _run("raise_memory_error")
    return module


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
    _ensure_loaded()
    v_out = np.empty(drive.size, dtype=np.float64)
    theta_out = np.empty(drive.size, dtype=np.float64)
    spikes_out = np.empty(drive.size, dtype=np.float64)
    v_final, theta_final, spike_count = _run(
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
    return {
        "v": v_out,
        "theta": theta_out,
        "spikes": spikes_out,
        "v_final": float(v_final),
        "theta_final": float(theta_final),
        "spike_count": int(spike_count),
    }
