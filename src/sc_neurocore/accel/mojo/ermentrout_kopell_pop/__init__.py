# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo-backed MPR mean-field batch

"""Typed ctypes facade for the Mojo MPR shared library."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import C_INT_MAX, finite_vector
from sc_neurocore.accel.mojo.isa_baseline import MOJO_TARGET_CPU
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.native_kernel import open_native_kernel
from sc_neurocore.neurons.models.ermentrout_kopell_pop import (
    ErmentroutKopellPopulationResult,
)

_ACCEL_ROOT = Path(__file__).resolve().parents[2]
_LIB_PATH = _ACCEL_ROOT / "mojo" / "ermentrout_kopell_pop" / "libermentrout_kopell_pop.so"

_KERNEL = open_native_kernel(
    _LIB_PATH,
    "ermentrout_kopell_pop_simulate_c",
    [
        ctypes.c_int32,
        *([ctypes.c_double] * 7),
        *([ctypes.c_void_p] * 5),
    ],
    build=(
        f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
        "-o libermentrout_kopell_pop.so ermentrout_kopell_pop.mojo"
    ),
    load=load_mojo_library,
    restype=ctypes.c_int32,
)
_HAS_MOJO_ERMENTROUT_KOPELL_POP = _KERNEL.available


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
    """Run the Mojo implementation of the complete MPR recurrence.

    A :class:`ValueError` says that the drive is not one row of finite values or is longer than the kernel counts, an
    :class:`ImportError` that the Mojo library is missing or does not fit this host.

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
    The Mojo kernel performs a validation pass before its output pass, so any
    rejected batch leaves all caller buffers unchanged.
    """
    drive = finite_vector(ext_input, "ext_input", C_INT_MAX)
    kernel = _KERNEL.require()
    r_trace = np.empty(drive.size, dtype=np.float64)
    v_trace = np.empty(drive.size, dtype=np.float64)
    r_final: npt.NDArray[np.float64] = np.empty(1, dtype=np.float64)
    v_final: npt.NDArray[np.float64] = np.empty(1, dtype=np.float64)
    status = kernel(
        drive.size,
        *(float(value) for value in (r_init, v_init, tau, delta, eta_bar, coupling, dt)),
        drive.ctypes.data,
        r_trace.ctypes.data,
        v_trace.ctypes.data,
        r_final.ctypes.data,
        v_final.ctypes.data,
    )
    if status == 4:
        raise FloatingPointError("ermentrout_kopell_pop_simulate_c rejected candidate state")
    if status != 0:
        raise RuntimeError(f"ermentrout_kopell_pop_simulate_c rejected code {status}")
    return {
        "r": r_trace,
        "v": v_trace,
        "r_final": float(r_final[0]),
        "v_final": float(v_final[0]),
    }


__all__ = ["_HAS_MOJO_ERMENTROUT_KOPELL_POP", "simulate_ermentrout_kopell_pop"]
