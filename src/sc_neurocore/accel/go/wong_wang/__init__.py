# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Go-backed Wong-Wang Euler/OU batch

"""Typed ctypes facade for the Go Wong-Wang shared library."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import C_INT_MAX, finite_vector
from sc_neurocore.accel.native_kernel import open_native_kernel

WongWangMapping = dict[str, npt.NDArray[np.float64] | float]

_KERNEL = open_native_kernel(
    Path(__file__).resolve().parent / "libwong_wang.so",
    "wong_wang_simulate_c",
    [
        ctypes.c_int,
        *([ctypes.c_double] * 12),
        *([ctypes.c_void_p] * 9),
        *([ctypes.POINTER(ctypes.c_double)] * 4),
    ],
    build="go build -buildmode=c-shared -o libwong_wang.so .",
    restype=ctypes.c_int,
)
_HAS_GO_WONG_WANG = _KERNEL.available


def _inputs(
    stim1: npt.ArrayLike,
    stim2: npt.ArrayLike,
    xi: npt.ArrayLike,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Convert and validate three one-dimensional input streams."""
    stim1_values = finite_vector(stim1, "stim1", C_INT_MAX)
    stim2_values = finite_vector(stim2, "stim2", C_INT_MAX)
    xi_values = finite_vector(xi, "xi")
    steps = stim1_values.size
    if stim2_values.size != steps:
        raise ValueError(f"stim1 and stim2 length mismatch: {steps} vs {stim2_values.size}")
    if xi_values.size != 2 * steps:
        raise ValueError(f"xi length must be 2 * n_steps ({2 * steps}): got {xi_values.size}")
    return stim1_values, stim2_values, xi_values


def simulate_wong_wang(
    s1_init: float,
    s2_init: float,
    noise1_init: float,
    noise2_init: float,
    tau_s: float,
    tau_ampa: float,
    gamma: float,
    j_n: float,
    j_cross: float,
    i_0: float,
    sigma: float,
    dt: float,
    stim1: npt.ArrayLike,
    stim2: npt.ArrayLike,
    xi: npt.ArrayLike,
) -> WongWangMapping:
    """Run the Go implementation of the published Euler/OU recurrence.

    A :class:`ValueError` says that an input trace has the wrong shape or length or
    holds a value that is not finite, an :class:`ImportError` that the Go library is
    missing or does not fit this host.

    Parameters
    ----------
    s1_init : float
        Initial NMDA gating fraction of the first population.
    s2_init : float
        Initial NMDA gating fraction of the second population.
    noise1_init : float
        Initial Ornstein-Uhlenbeck current of the first population.
    noise2_init : float
        Initial Ornstein-Uhlenbeck current of the second population.
    tau_s : float
        Time constant of the NMDA gates in seconds.
    tau_ampa : float
        Time constant of the AMPA noise currents in seconds.
    gamma : float
        Kinetic factor of the gate activation.
    j_n : float
        Coupling of a population to itself in nA.
    j_cross : float
        Coupling between the two populations in nA.
    i_0 : float
        Common background current in nA.
    sigma : float
        Amplitude of the noise currents in nA.
    dt : float
        Time step in seconds.
    stim1 : npt.ArrayLike
        External current of the first population, one value per step.
    stim2 : npt.ArrayLike
        External current of the second population, one value per step.
    xi : npt.ArrayLike
        Standard-normal samples, two per step, interleaved.

    Returns
    -------
    WongWangMapping
        Six traces after the update and the four final dynamic states.

    Raises
    ------
    FloatingPointError
        If a computed current or state leaves its range.
    RuntimeError
        If the kernel rejects a parameter.
    """
    stim1_values, stim2_values, xi_values = _inputs(stim1, stim2, xi)
    kernel = _KERNEL.require()
    steps = stim1_values.size
    traces = [np.empty(steps, dtype=np.float64) for _ in range(6)]
    finals = [ctypes.c_double(0.0) for _ in range(4)]
    rc = kernel(
        steps,
        *(
            ctypes.c_double(value)
            for value in (
                s1_init,
                s2_init,
                noise1_init,
                noise2_init,
                tau_s,
                tau_ampa,
                gamma,
                j_n,
                j_cross,
                i_0,
                sigma,
                dt,
            )
        ),
        stim1_values.ctypes.data,
        stim2_values.ctypes.data,
        xi_values.ctypes.data,
        *(trace.ctypes.data for trace in traces),
        *(ctypes.byref(final) for final in finals),
    )
    if rc in (4, 5):
        raise FloatingPointError("wong_wang_simulate_c reached a state out of its range")
    if rc != 0:
        raise RuntimeError(f"wong_wang_simulate_c rejected the contract with code {rc}")
    return {
        "s1": traces[0],
        "s2": traces[1],
        "noise1": traces[2],
        "noise2": traces[3],
        "r1": traces[4],
        "r2": traces[5],
        "s1_final": finals[0].value,
        "s2_final": finals[1].value,
        "noise1_final": finals[2].value,
        "noise2_final": finals[3].value,
    }
