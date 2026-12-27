# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Go-backed MPR mean-field batch

"""Typed ctypes facade for the Go MPR shared library."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import C_INT_MAX, finite_vector
from sc_neurocore.accel.native_kernel import open_native_kernel
from sc_neurocore.neurons.models.ermentrout_kopell_pop import (
    ErmentroutKopellPopulationResult,
)

_ACCEL_ROOT = Path(__file__).resolve().parents[2]
_LIB_PATH = _ACCEL_ROOT / "go" / "ermentrout_kopell_pop" / "libermentrout_kopell_pop.so"

_KERNEL = open_native_kernel(
    _LIB_PATH,
    "ermentrout_kopell_pop_simulate_c",
    [
        ctypes.c_int32,
        *([ctypes.c_double] * 7),
        *([ctypes.c_void_p] * 5),
    ],
    build="go build -buildmode=c-shared -o libermentrout_kopell_pop.so .",
    restype=ctypes.c_int32,
)
_HAS_GO_ERMENTROUT_KOPELL_POP = _KERNEL.available


def simulate_ermentrout_kopell_pop(
    r_init: float,
    v_init: float,
    tau: float,
    delta: float,
    eta_bar: float,
    coupling: float,
    dt: float,
    ext_input: npt.ArrayLike,
) -> ErmentroutKopellPopulationResult:
    """Run the Go implementation of the complete MPR recurrence.

    A :class:`ValueError` says that the drive is not one row of finite values or is longer than the kernel counts, an
    :class:`ImportError` that the Go library is missing or does not fit this host.

    Parameters
    ----------
    r_init : float
        Initial firing rate of the population.
    v_init : float
        Initial mean membrane potential.
    tau : float
        Time constant.
    delta : float
        Half width of the distribution of excitabilities.
    eta_bar : float
        Centre of that distribution.
    coupling : float
        Synaptic weight of the population on itself.
    dt : float
        Explicit-Euler step.
    ext_input : npt.ArrayLike
        One finite external drive value per step.

    Returns
    -------
    ErmentroutKopellPopulationResult
        Post-update ``r`` and ``v`` traces plus both final-state receipts.

    Raises
    ------
    RuntimeError
        If the kernel rejects the configuration.
    FloatingPointError
        If a finite valid-entry recurrence produces an invalid candidate state.

    Notes
    -----
    The Go boundary stages the full trajectory and writes caller buffers only
    after the entire batch succeeds.
    """
    drive = finite_vector(ext_input, "ext_input", C_INT_MAX)
    kernel = _KERNEL.require()
    r_trace = np.empty(drive.size, dtype=np.float64)
    v_trace = np.empty(drive.size, dtype=np.float64)
    r_final = ctypes.c_double(0.0)
    v_final = ctypes.c_double(0.0)
    status = kernel(
        drive.size,
        *(ctypes.c_double(value) for value in (r_init, v_init, tau, delta, eta_bar, coupling, dt)),
        drive.ctypes.data,
        r_trace.ctypes.data,
        v_trace.ctypes.data,
        ctypes.byref(r_final),
        ctypes.byref(v_final),
    )
    if status == 4:
        raise FloatingPointError("ermentrout_kopell_pop_simulate_c rejected candidate state")
    if status != 0:
        raise RuntimeError(f"ermentrout_kopell_pop_simulate_c rejected code {status}")
    return {
        "r": r_trace,
        "v": v_trace,
        "r_final": r_final.value,
        "v_final": v_final.value,
    }


__all__ = ["_HAS_GO_ERMENTROUT_KOPELL_POP", "simulate_ermentrout_kopell_pop"]
