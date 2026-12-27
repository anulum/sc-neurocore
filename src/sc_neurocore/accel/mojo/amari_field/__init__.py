# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo wrapper of the Amari neural-field batch

"""Typed ctypes facade for the Mojo shared library of the Amari neural-field batch."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.batch_inputs import finite_table
from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.mojo.isa_baseline import MOJO_TARGET_CPU
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.native_kernel import open_native_kernel

_KERNEL = open_native_kernel(
    Path(__file__).resolve().parent / "libamari_field.so",
    "amari_field_simulate_c",
    [ctypes.c_int64, ctypes.c_int64, *([ctypes.c_double] * 7), *([ctypes.c_void_p] * 5)],
    build=(
        f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
        "-o libamari_field.so amari_field.mojo"
    ),
    load=load_mojo_library,
)
_HAS_MOJO_AMARI_FIELD = _KERNEL.available


def simulate_amari_field(
    u_init: npt.ArrayLike,
    tau: float,
    a_exc: float,
    a_width: float,
    b_inh: float,
    b_width: float,
    dx: float,
    dt: float,
    currents: npt.ArrayLike,
) -> dict[str, object]:
    """Run the Amari neural-field batch through the Mojo library.

    A :class:`ValueError` says that the state is not one row of finite values or that the input is
    not a finite table with one column for each site, an :class:`ImportError` that the Mojo library
    is missing or does not fit this host.

    Parameters
    ----------
    u_init : npt.ArrayLike
        Initial state of the field, one value for each site of the ring.
    tau : float
        Time constant of the field.
    a_exc : float
        Amplitude of the local excitation.
    a_width : float
        Inverse width of the local excitation.
    b_inh : float
        Amplitude of the distal inhibition.
    b_width : float
        Inverse width of the distal inhibition.
    dx : float
        Distance between two sites.
    dt : float
        Time step.
    currents : npt.ArrayLike
        Input of shape ``(steps, sites)``.

    Returns
    -------
    dict[str, object]
        ``states`` of all sites and the fraction ``mean_rates`` of active sites after each step, and
        ``final_state``.

    Raises
    ------
    FloatingPointError
        If the kernel refuses the number of sites (status 1), a parameter (2) or an interaction
        that is not excitatory nearby and inhibitory far away (4), or if a computed state is not
        finite (5).
    """
    state = finite_vector(u_init, "u_init")
    drive = finite_table(currents, "currents", state.size)
    kernel = _KERNEL.require()
    steps = drive.shape[0]
    states = np.empty_like(drive)
    rates = np.empty(steps, dtype=np.float64)
    final = np.empty_like(state)
    status = kernel(
        steps,
        state.size,
        tau,
        a_exc,
        a_width,
        b_inh,
        b_width,
        dx,
        dt,
        state.ctypes.data,
        drive.ctypes.data,
        states.ctypes.data,
        rates.ctypes.data,
        final.ctypes.data,
    )
    if status != 0:
        raise FloatingPointError(f"Mojo Amari field batch failed with status {status}")
    return {"states": states, "mean_rates": rates, "final_state": final}


__all__ = ["_HAS_MOJO_AMARI_FIELD", "simulate_amari_field"]
