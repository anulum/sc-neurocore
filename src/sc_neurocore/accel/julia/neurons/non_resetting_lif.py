# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — dedicated Julia neuron facade

"""Python entry points of the Julia kernels of the MAT(1) and SC adaptive non-resetting LIF."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.julia.neurons._runtime import KERNEL_DIR

_KERNEL = JuliaKernel(KERNEL_DIR / "non_resetting_lif.jl", "NonResettingLifAccel")
_ensure_non_resetting_lif_loaded = _KERNEL.require
_SC_KERNEL = JuliaKernel(
    KERNEL_DIR / "sc_non_resetting_adaptive_lif.jl", "SCNonResettingAdaptiveLifAccel"
)
_ensure_sc_non_resetting_adaptive_lif_loaded = _SC_KERNEL.require


def simulate_non_resetting_lif(
    currents: npt.ArrayLike,
    *,
    v: float = 0.0,
    theta: float = 0.0,
    refractory_remaining: float = 0.0,
    omega: float = 19.0,
    tau_m: float = 5.0,
    tau_theta: float = 50.0,
    alpha: float = 37.0,
    resistance: float = 50.0,
    refractory_period: float = 2.0,
    dt: float = 0.001,
) -> dict[str, object]:
    """Run a complete source MAT(1) state and event trace in Julia.

    A :class:`FloatingPointError` says that a computed state left its range, a
    :class:`ValueError` that an argument was refused. An :class:`ImportError` says that the host
    has no working Julia, a :class:`FileNotFoundError` that the source of the kernel is missing.

    Parameters
    ----------
    currents : npt.ArrayLike
        Input current, one value per step.
    v : float, default=0.0
        Initial voltage relative to rest.
    theta : float, default=0.0
        Initial threshold history.
    refractory_remaining : float, default=0.0
        Rest of the refractory interval at the start.
    omega : float, default=19.0
        Baseline of the threshold.
    tau_m : float, default=5.0
        Time constant of the membrane.
    tau_theta : float, default=50.0
        Time constant of the threshold history.
    alpha : float, default=37.0
        Increment of the threshold history at a spike.
    resistance : float, default=50.0
        Membrane resistance.
    refractory_period : float, default=2.0
        Length of the refractory interval.
    dt : float, default=0.001
        Time step.

    Returns
    -------
    dict[str, object]
        The ``voltages``, ``theta``, ``refractory`` and ``events`` traces and the final states.
    """
    drive = finite_vector(currents, "currents")
    state = _KERNEL.require().NonResettingLIFNeuronState(
        *(
            float(value)
            for value in (
                v,
                theta,
                refractory_remaining,
                omega,
                tau_m,
                tau_theta,
                alpha,
                resistance,
                refractory_period,
                dt,
            )
        )
    )
    result = _KERNEL.run("simulate", drive, state)
    return {
        "voltages": np.asarray(result.voltages, dtype=np.float64),
        "theta": np.asarray(result.theta, dtype=np.float64),
        "refractory": np.asarray(result.refractory, dtype=np.float64),
        "events": np.asarray(result.events, dtype=np.int64),
        "v_final": float(result.state.v),
        "theta_final": float(result.state.theta),
        "refractory_final": float(result.state.refractory_remaining),
    }


def simulate_sc_non_resetting_adaptive_lif(
    currents: npt.ArrayLike,
    *,
    v: float = -65.0,
    theta: float = -50.0,
    v_rest: float = -65.0,
    theta_rest: float = -50.0,
    delta_theta: float = 5.0,
    tau_m: float = 10.0,
    tau_theta: float = 50.0,
    r_m: float = 1.0,
    dt: float = 0.1,
) -> dict[str, object]:
    """Run a complete SC adaptive non-resetting LIF state and event trace in Julia.

    It raises what :func:`simulate_non_resetting_lif` raises, for the same reasons.

    Parameters
    ----------
    currents : npt.ArrayLike
        Input current, one value per step.
    v : float, default=-65.0
        Initial voltage.
    theta : float, default=-50.0
        Initial threshold.
    v_rest : float, default=-65.0
        Resting voltage.
    theta_rest : float, default=-50.0
        Resting threshold.
    delta_theta : float, default=5.0
        Increment of the threshold at a spike.
    tau_m : float, default=10.0
        Time constant of the membrane.
    tau_theta : float, default=50.0
        Time constant of the threshold.
    r_m : float, default=1.0
        Membrane resistance.
    dt : float, default=0.1
        Time step.

    Returns
    -------
    dict[str, object]
        The ``voltages``, ``theta`` and ``events`` traces and the two final states.
    """
    drive = finite_vector(currents, "currents")
    state = _SC_KERNEL.require().SCNonResettingAdaptiveLIFNeuronState(
        *(
            float(value)
            for value in (v, theta, v_rest, theta_rest, delta_theta, tau_m, tau_theta, r_m, dt)
        )
    )
    result = _SC_KERNEL.run("simulate", drive, state)
    return {
        "voltages": np.asarray(result.voltages, dtype=np.float64),
        "theta": np.asarray(result.theta, dtype=np.float64),
        "events": np.asarray(result.events, dtype=np.int64),
        "v_final": float(result.state.v),
        "theta_final": float(result.state.theta),
    }


__all__ = ["simulate_non_resetting_lif", "simulate_sc_non_resetting_adaptive_lif"]
