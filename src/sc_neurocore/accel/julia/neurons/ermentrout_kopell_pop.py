# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia facade of the MPR model

"""Python entry point of the Julia kernel of the Montbrió–Pazó–Roxin population."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.julia.neurons._runtime import KERNEL_DIR

_KERNEL = JuliaKernel(KERNEL_DIR / "ermentrout_kopell_pop.jl", "ErmentroutKopellPopAccel")
_ensure_ermentrout_kopell_pop_loaded = _KERNEL.require


def simulate_ermentrout_kopell_pop(
    r_init: float,
    v_init: float,
    tau: float,
    delta: float,
    eta_bar: float,
    coupling: float,
    dt: float,
    ext_input: npt.ArrayLike,
) -> dict[str, npt.NDArray[np.float64] | float]:
    """Run the Julia implementation of the complete MPR recurrence.

    A :class:`ValueError` says that the configuration or the drive was refused,
    a :class:`FloatingPointError` that the recurrence reached an invalid state.
    An :class:`ImportError` says that the host has no working Julia, a
    :class:`FileNotFoundError` that the source of the kernel is missing.

    Parameters
    ----------
    r_init : float
        Initial firing rate of the population.
    v_init : float
        Initial mean membrane potential.
    tau : float
        Membrane time constant.
    delta : float
        Half width of the distribution of the excitabilities.
    eta_bar : float
        Centre of the distribution of the excitabilities.
    coupling : float
        Synaptic coupling inside the population.
    dt : float
        Step of the explicit Euler update.
    ext_input : npt.ArrayLike
        External drive, one finite value per step.

    Returns
    -------
    dict[str, npt.NDArray[np.float64] | float]
        The ``r`` and ``v`` traces after the update and both final states.
    """
    drive = finite_vector(ext_input, "ext_input")
    r_out = np.empty(drive.size, dtype=np.float64)
    v_out = np.empty(drive.size, dtype=np.float64)
    r_final, v_final = _KERNEL.run(
        "simulate_ermentrout_kopell_pop_b",
        r_init,
        v_init,
        tau,
        delta,
        eta_bar,
        coupling,
        dt,
        drive,
        r_out,
        v_out,
    )
    return {
        "r": r_out,
        "v": v_out,
        "r_final": float(r_final),
        "v_final": float(v_final),
    }


__all__ = ["simulate_ermentrout_kopell_pop"]
