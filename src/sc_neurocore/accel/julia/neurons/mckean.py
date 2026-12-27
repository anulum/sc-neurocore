# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia facades of the McKean and SC triangular recurrences

"""Python entry points of the Julia kernels of the McKean neuron and the SC triangular recurrence."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.julia.neurons._runtime import KERNEL_DIR
from sc_neurocore.accel.state_refusals import value_refusals

_MCKEAN = JuliaKernel(KERNEL_DIR / "mckean.jl", "McKeanAccel")
_SC_TRIANGULAR_MCKEAN = JuliaKernel(
    KERNEL_DIR / "sc_triangular_mckean.jl", "SCTriangularMcKeanAccel"
)
_ensure_mckean_loaded = _MCKEAN.require
_ensure_sc_triangular_mckean_loaded = _SC_TRIANGULAR_MCKEAN.require


def simulate_mckean(
    currents: npt.ArrayLike,
    *,
    v: float = 0.0,
    w: float = 0.0,
    a: float = 0.25,
    lambda_: float = 1.0,
    mu: float = 1.0,
    b: float = 0.01,
    dt: float = 0.1,
) -> dict[str, object]:
    """Run the Julia implementation of the McKean recurrence.

    A :class:`ValueError` says that the currents are no finite row, or that the kernel refuses the configuration or a
    state that it computes. An :class:`ImportError` says that the host has no working Julia, a
    :class:`FileNotFoundError` that the source of the kernel is missing.

    Parameters
    ----------
    currents : npt.ArrayLike
        Input current, one value per step.
    v : float, default=0.0
        Initial voltage, within 1e6 of zero.
    w : float, default=0.0
        Initial recovery, within 1e6 of zero.
    a : float, default=0.25
        Voltage of the switching line.
    lambda_ : float, default=1.0
        Decay rate of the voltage.
    mu : float, default=1.0
        Drive above the switching line, more than ``lambda_ * a``.
    b : float, default=0.01
        Rate of the recovery.
    dt : float, default=0.1
        Time step, at most 1.

    Returns
    -------
    dict[str, object]
        ``voltages``, ``recovery`` and ``events`` after each step, ``v_final`` and ``w_final``.
    """
    drive = finite_vector(currents, "currents")
    configuration = (v, w, a, lambda_, mu, b, dt)
    with value_refusals():
        result = _MCKEAN.run("simulate", drive, *(float(value) for value in configuration))
    return {
        "voltages": np.asarray(result.voltages, dtype=np.float64),
        "recovery": np.asarray(result.recovery, dtype=np.float64),
        "events": np.asarray(result.events, dtype=np.int64),
        "v_final": float(result.state.v),
        "w_final": float(result.state.w),
    }


__all__ = ["simulate_mckean"]
