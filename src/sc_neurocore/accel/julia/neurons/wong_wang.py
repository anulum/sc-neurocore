# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia facade of the Wong-Wang model

"""Python entry point of the Julia kernel of the reduced Wong-Wang decision model."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.julia.neurons._runtime import KERNEL_DIR

_KERNEL = JuliaKernel(KERNEL_DIR / "wong_wang.jl", "WongWangAccel")
_ensure_wong_wang_loaded = _KERNEL.require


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
) -> dict[str, npt.NDArray[np.float64] | float]:
    """Run the Julia implementation of the published Euler/OU recurrence.

    A :class:`FloatingPointError` says that a computed state left its range, a
    :class:`ValueError` also that the configuration was refused. An :class:`ImportError` says that the host has no working Julia, a
    :class:`FileNotFoundError` that the source of the kernel is missing.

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
        Time constant of the NMDA gates.
    tau_ampa : float
        Time constant of the AMPA noise currents.
    gamma : float
        Kinetic factor of the gate activation.
    j_n : float
        Coupling of a population to itself.
    j_cross : float
        Coupling between the two populations.
    i_0 : float
        Common background current.
    sigma : float
        Amplitude of the noise currents.
    dt : float
        Time step.
    stim1 : npt.ArrayLike
        External current of the first population, one value per step.
    stim2 : npt.ArrayLike
        External current of the second population, one value per step.
    xi : npt.ArrayLike
        Standard-normal samples, two per step, interleaved.

    Returns
    -------
    dict[str, npt.NDArray[np.float64] | float]
        Six traces after the update and the four final dynamic states.

    Raises
    ------
    ValueError
        If the three input traces do not have matching lengths.
    """
    stim1_arr = finite_vector(stim1, "stim1")
    stim2_arr = finite_vector(stim2, "stim2")
    xi_arr = finite_vector(xi, "xi")
    n = stim1_arr.size
    if stim2_arr.size != n:
        raise ValueError(f"stim1 and stim2 length mismatch: {n} vs {stim2_arr.size}")
    if xi_arr.size != 2 * n:
        raise ValueError(f"xi length must be 2 * n_steps ({2 * n}): got {xi_arr.size}")
    s1_out: npt.NDArray[np.float64] = np.empty(n, dtype=np.float64)
    s2_out: npt.NDArray[np.float64] = np.empty(n, dtype=np.float64)
    noise1_out: npt.NDArray[np.float64] = np.empty(n, dtype=np.float64)
    noise2_out: npt.NDArray[np.float64] = np.empty(n, dtype=np.float64)
    r1_out: npt.NDArray[np.float64] = np.empty(n, dtype=np.float64)
    r2_out: npt.NDArray[np.float64] = np.empty(n, dtype=np.float64)
    s1_final, s2_final, noise1_final, noise2_final = _KERNEL.run(
        "simulate_wong_wang_b",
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
        stim1_arr,
        stim2_arr,
        xi_arr,
        s1_out,
        s2_out,
        noise1_out,
        noise2_out,
        r1_out,
        r2_out,
    )
    return {
        "s1": s1_out,
        "s2": s2_out,
        "noise1": noise1_out,
        "noise2": noise2_out,
        "r1": r1_out,
        "r2": r2_out,
        "s1_final": float(s1_final),
        "s2_final": float(s2_final),
        "noise1_final": float(noise1_final),
        "noise2_final": float(noise2_final),
    }


__all__ = ["simulate_wong_wang"]
