# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia facade of the Amari neural-field batch

"""Python entry point of the Julia kernel of the Amari neural-field batch."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.batch_inputs import finite_table
from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.julia.neurons._runtime import KERNEL_DIR

_KERNEL = JuliaKernel(KERNEL_DIR / "amari_field.jl", "AmariFieldAccel")
_ensure_amari_field_loaded = _KERNEL.require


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
    """Run the Amari neural-field batch through the Julia kernel.

    A :class:`ValueError` says that the state is not one row of finite values, that the input is
    not a finite table with one column for each site, or that the kernel refused a parameter, a
    :class:`FloatingPointError` that a computed state is not finite. An :class:`ImportError` says
    that the host has no working Julia, a :class:`FileNotFoundError` that the source of the kernel
    is missing.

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
    """
    state = finite_vector(u_init, "u_init")
    drive = finite_table(currents, "currents", state.size)
    states = np.empty_like(drive)
    rates = np.empty(drive.shape[0], dtype=np.float64)
    final = _KERNEL.run(
        "simulate_amari_field_b",
        state,
        tau,
        a_exc,
        a_width,
        b_inh,
        b_width,
        dx,
        dt,
        drive,
        states,
        rates,
    )
    return {
        "states": states,
        "mean_rates": rates,
        "final_state": np.asarray(final, dtype=np.float64),
    }


__all__ = ["simulate_amari_field"]
