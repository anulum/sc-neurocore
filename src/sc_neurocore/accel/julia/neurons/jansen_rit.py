# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia facade of the Jansen–Rit model

"""Python entry point of the Julia kernel of the Jansen–Rit cortical column."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.julia.neurons._runtime import KERNEL_DIR

_KERNEL = JuliaKernel(KERNEL_DIR / "jansen_rit.jl", "JansenRitAccel")
_ensure_jansen_rit_loaded = _KERNEL.require


def simulate_jansen_rit(
    y0_init: float,
    y3_init: float,
    y1_init: float,
    y4_init: float,
    y2_init: float,
    y5_init: float,
    a_exc: float,
    b_exc: float,
    a_rate: float,
    b_rate: float,
    c: float,
    e0: float,
    v0: float,
    r: float,
    dt: float,
    p_ext: npt.ArrayLike,
) -> dict[str, npt.NDArray[np.float64] | float]:
    """Run the Julia equation-(6) recurrence and return complete traces.

    A :class:`FloatingPointError` says that a computed state left its range, a
    :class:`ValueError` also that the configuration was refused. An :class:`ImportError` says that the host has no working Julia, a
    :class:`FileNotFoundError` that the source of the kernel is missing.

    Parameters
    ----------
    y0_init : float
        Initial value of the state ``y0``.
    y3_init : float
        Initial value of the state ``y3``.
    y1_init : float
        Initial value of the state ``y1``.
    y4_init : float
        Initial value of the state ``y4``.
    y2_init : float
        Initial value of the state ``y2``.
    y5_init : float
        Initial value of the state ``y5``.
    a_exc : float
        Largest excitatory postsynaptic potential.
    b_exc : float
        Largest inhibitory postsynaptic potential.
    a_rate : float
        Inverse time constant of the excitatory synapses.
    b_rate : float
        Inverse time constant of the inhibitory synapses.
    c : float
        Connectivity constant.
    e0 : float
        Half of the largest firing rate.
    v0 : float
        Potential at half of the largest firing rate.
    r : float
        Slope of the firing-rate function.
    dt : float
        Time step.
    p_ext : npt.ArrayLike
        External drive, one value per step.

    Returns
    -------
    dict[str, npt.NDArray[np.float64] | float]
        Six state traces and the ``eeg`` trace after the update, and the six final states.
    """
    drive = finite_vector(p_ext, "p_ext")
    traces: list[npt.NDArray[np.float64]] = [
        np.empty(drive.size, dtype=np.float64) for _ in range(7)
    ]
    finals = _KERNEL.run(
        "simulate_jansen_rit_b",
        y0_init,
        y3_init,
        y1_init,
        y4_init,
        y2_init,
        y5_init,
        a_exc,
        b_exc,
        a_rate,
        b_rate,
        c,
        e0,
        v0,
        r,
        dt,
        drive,
        *traces,
    )
    keys = ("y0", "y3", "y1", "y4", "y2", "y5", "eeg")
    result: dict[str, npt.NDArray[np.float64] | float] = {
        key: trace for key, trace in zip(keys, traces, strict=True)
    }
    for key, final in zip(keys[:6], finals, strict=True):
        result[f"{key}_final"] = float(final)
    return result


__all__ = ["simulate_jansen_rit"]
