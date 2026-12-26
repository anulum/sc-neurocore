# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia facade of the Wilson-Cowan model

"""Python entry point of the Julia kernel of the Wilson-Cowan rate model."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.julia.neurons._runtime import KERNEL_DIR

_KERNEL = JuliaKernel(KERNEL_DIR / "wilson_cowan.jl", "WilsonCowanAccel")
_ensure_wilson_cowan_loaded = _KERNEL.require


def simulate_wilson_cowan(
    e_init: float,
    i_init: float,
    w_ee: float,
    w_ei: float,
    w_ie: float,
    w_ii: float,
    tau_e: float,
    tau_i: float,
    a: float,
    theta: float,
    dt: float,
    ext_input: npt.ArrayLike,
) -> dict[str, npt.NDArray[np.float64] | float]:
    """Run the Julia-accelerated N-step Wilson-Cowan simulator.

    The external drive must be a one-dimensional time series. The wrapper
    validates that shape before Julia dispatch so the kernel never receives an
    implicitly flattened matrix. Returned values match
    ``sc_neurocore_engine.py_wilson_cowan_simulate``: per-step ``e`` and ``i``
    arrays plus final scalar rates. A :class:`ValueError` says that the
    configuration was refused, a :class:`FloatingPointError` that a rate or a
    derivative left its range. An :class:`ImportError` says that the host has
    no working Julia, a :class:`FileNotFoundError` that the source of the
    kernel is missing.

    Parameters
    ----------
    e_init : float
        Initial rate of the excitatory population.
    i_init : float
        Initial rate of the inhibitory population.
    w_ee : float
        Weight from the excitatory to the excitatory population.
    w_ei : float
        Weight with which the inhibitory population lowers the excitatory one.
    w_ie : float
        Weight with which the excitatory population drives the inhibitory one.
    w_ii : float
        Weight from the inhibitory to the inhibitory population.
    tau_e : float
        Time constant of the excitatory population.
    tau_i : float
        Time constant of the inhibitory population.
    a : float
        Slope of the response function.
    theta : float
        Threshold of the response function.
    dt : float
        Time step.
    ext_input : npt.ArrayLike
        External drive, one value per step.

    Returns
    -------
    dict[str, npt.NDArray[np.float64] | float]
        Both rate traces after the update and the two final rates.
    """
    ext_input_arr = finite_vector(ext_input, "ext_input")
    n = ext_input_arr.size
    e_out: npt.NDArray[np.float64] = np.empty(n, dtype=np.float64)
    i_out: npt.NDArray[np.float64] = np.empty(n, dtype=np.float64)
    e_final, i_final = _KERNEL.run(
        "simulate_wilson_cowan_b",
        e_init,
        i_init,
        w_ee,
        w_ei,
        w_ie,
        w_ii,
        tau_e,
        tau_i,
        a,
        theta,
        dt,
        ext_input_arr,
        e_out,
        i_out,
    )
    return {
        "e": e_out,
        "i": i_out,
        "e_final": float(e_final),
        "i_final": float(i_final),
    }


__all__ = ["simulate_wilson_cowan"]
