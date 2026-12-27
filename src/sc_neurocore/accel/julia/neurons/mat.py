# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia facade of the MAT* and SC resetting-MAT neurons

"""Python entry points of the Julia kernels of the MAT* and SC resetting-MAT neurons."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.julia.neurons._runtime import KERNEL_DIR

_KERNEL = JuliaKernel(KERNEL_DIR / "mat.jl", "MatAccel")
_ensure_mat_loaded = _KERNEL.require
_SC_KERNEL = JuliaKernel(KERNEL_DIR / "sc_resetting_mat.jl", "SCResettingMatAccel")
_ensure_sc_resetting_mat_loaded = _SC_KERNEL.require


def simulate_mat(
    currents: npt.ArrayLike,
    *,
    v: float = 0.0,
    theta1: float = 0.0,
    theta2: float = 0.0,
    refractory_remaining: float = 0.0,
    omega: float = 19.0,
    tau_m: float = 5.0,
    tau_1: float = 10.0,
    tau_2: float = 200.0,
    alpha_1: float = 37.0,
    alpha_2: float = 2.0,
    resistance: float = 50.0,
    refractory_period: float = 2.0,
    dt: float = 0.001,
) -> dict[str, object]:
    """Run one complete batch of the MAT* neuron in Julia.

    A :class:`FloatingPointError` says that a computed state left its range, a
    :class:`ValueError` that an argument was refused. An :class:`ImportError` says that the host
    has no working Julia, a :class:`FileNotFoundError` that the source of the kernel is missing.

    Parameters
    ----------
    currents : npt.ArrayLike
        Input current, one value per step.
    v : float, default=0.0
        Initial voltage relative to rest.
    theta1 : float, default=0.0
        Initial fast threshold history.
    theta2 : float, default=0.0
        Initial slow threshold history.
    refractory_remaining : float, default=0.0
        Rest of the refractory interval at the start.
    omega : float, default=19.0
        Baseline of the threshold.
    tau_m : float, default=5.0
        Time constant of the membrane.
    tau_1 : float, default=10.0
        Time constant of the fast threshold history.
    tau_2 : float, default=200.0
        Time constant of the slow threshold history.
    alpha_1 : float, default=37.0
        Increment of the fast threshold history at a spike.
    alpha_2 : float, default=2.0
        Increment of the slow threshold history at a spike.
    resistance : float, default=50.0
        Membrane resistance.
    refractory_period : float, default=2.0
        Length of the refractory interval.
    dt : float, default=0.001
        Time step.

    Returns
    -------
    dict[str, object]
        The ``voltages``, ``theta1``, ``theta2``, ``refractory`` and ``events`` traces and the
        final states.
    """
    drive = finite_vector(currents, "currents")
    state = _KERNEL.require().MATNeuronState(
        float(v),
        float(theta1),
        float(theta2),
        float(refractory_remaining),
        float(omega),
        float(tau_m),
        float(tau_1),
        float(tau_2),
        float(alpha_1),
        float(alpha_2),
        float(resistance),
        float(refractory_period),
        float(dt),
    )
    result = _KERNEL.run("simulate", drive, state)
    return {
        "voltages": np.asarray(result.voltages, dtype=np.float64),
        "theta1": np.asarray(result.theta1, dtype=np.float64),
        "theta2": np.asarray(result.theta2, dtype=np.float64),
        "refractory": np.asarray(result.refractory, dtype=np.float64),
        "events": np.asarray(result.events, dtype=np.int64),
        "v_final": float(result.state.v),
        "theta1_final": float(result.state.theta1),
        "theta2_final": float(result.state.theta2),
        "refractory_final": float(result.state.refractory_remaining),
    }


def simulate_sc_resetting_mat(
    currents: npt.ArrayLike,
    *,
    v: float = -70.0,
    theta1: float = 0.0,
    theta2: float = 0.0,
    v_rest: float = -70.0,
    v_reset: float = -70.0,
    v_threshold_base: float = -50.0,
    tau_m: float = 10.0,
    tau_1: float = 10.0,
    tau_2: float = 200.0,
    h1: float = 5.0,
    h2: float = 3.0,
    resistance: float = 1.0,
    dt: float = 1.0,
) -> dict[str, object]:
    """Run one complete batch of the SC resetting-MAT neuron in Julia.

    A :class:`FloatingPointError` says that a computed state left its range, a
    :class:`ValueError` that an argument was refused. An :class:`ImportError` says that the host
    has no working Julia, a :class:`FileNotFoundError` that the source of the kernel is missing.

    Parameters
    ----------
    currents : npt.ArrayLike
        Input current, one value per step.
    v : float, default=-70.0
        Initial voltage.
    theta1 : float, default=0.0
        Initial fast threshold history.
    theta2 : float, default=0.0
        Initial slow threshold history.
    v_rest : float, default=-70.0
        Resting voltage.
    v_reset : float, default=-70.0
        Voltage after a spike.
    v_threshold_base : float, default=-50.0
        Baseline of the threshold.
    tau_m : float, default=10.0
        Time constant of the membrane.
    tau_1 : float, default=10.0
        Time constant of the fast threshold history.
    tau_2 : float, default=200.0
        Time constant of the slow threshold history.
    h1 : float, default=5.0
        Increment of the fast threshold history at a spike.
    h2 : float, default=3.0
        Increment of the slow threshold history at a spike.
    resistance : float, default=1.0
        Membrane resistance.
    dt : float, default=1.0
        Time step.

    Returns
    -------
    dict[str, object]
        The ``voltages``, ``theta1``, ``theta2`` and ``events`` traces and the final states.
    """
    drive = finite_vector(currents, "currents")
    state = _SC_KERNEL.require().SCResettingMATNeuronState(
        float(v),
        float(theta1),
        float(theta2),
        float(v_rest),
        float(v_reset),
        float(v_threshold_base),
        float(tau_m),
        float(tau_1),
        float(tau_2),
        float(h1),
        float(h2),
        float(resistance),
        float(dt),
    )
    result = _SC_KERNEL.run("simulate", drive, state)
    return {
        "voltages": np.asarray(result.voltages, dtype=np.float64),
        "theta1": np.asarray(result.theta1, dtype=np.float64),
        "theta2": np.asarray(result.theta2, dtype=np.float64),
        "events": np.asarray(result.events, dtype=np.int64),
        "v_final": float(result.state.v),
        "theta1_final": float(result.state.theta1),
        "theta2_final": float(result.state.theta2),
    }


__all__ = ["simulate_mat", "simulate_sc_resetting_mat"]
