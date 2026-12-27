# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia facades of the energy-based LIF models

"""Python entry points of the Julia kernels of the two energy-based integrate-and-fire models."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.julia.neurons._runtime import KERNEL_DIR

_KERNEL = JuliaKernel(KERNEL_DIR / "energy_lif.jl", "EnergyLifAccel")
_ensure_energy_lif_loaded = _KERNEL.require
_SC_NORMALIZED_KERNEL = JuliaKernel(
    KERNEL_DIR / "sc_normalized_energy_lif.jl", "SCNormalizedEnergyLifAccel"
)
_ensure_sc_normalized_energy_lif_loaded = _SC_NORMALIZED_KERNEL.require


def _batch(result: Any) -> dict[str, object]:
    """Copy the traces and the final state that both kernels return into NumPy arrays."""
    return {
        "voltages": np.asarray(result.voltages, dtype=np.float64),
        "epsilon": np.asarray(result.epsilon, dtype=np.float64),
        "events": np.asarray(result.events, dtype=np.int64),
        "v_final": float(result.state.v),
        "epsilon_final": float(result.state.epsilon),
    }


def simulate_energy_lif(
    currents: npt.ArrayLike,
    *,
    v: float = -61.0,
    epsilon: float = 0.32,
    capacitance: float = 100.0,
    g_leak: float = 9.0,
    e_0: float = -62.5,
    e_u: float = -58.5,
    e_d: float = -40.0,
    e_f: float = -62.0,
    v_threshold: float = -59.0,
    v_reset: float = -62.0,
    alpha: float = 1.0,
    epsilon_0: float = 0.5,
    epsilon_c: float = 0.18,
    delta: float = 0.01,
    tau_e: float = 200.0,
    dt: float = 0.1,
) -> dict[str, object]:
    """Run the Fardet-Levina eLIF batch through the Julia kernel.

    A :class:`ValueError` says that the current is not one row of finite values or that the kernel
    refused the configuration, a :class:`FloatingPointError` that a computed state left its range.
    An :class:`ImportError` says that the host has no working Julia, a :class:`FileNotFoundError`
    that the source of the kernel is missing.

    Parameters
    ----------
    currents : npt.ArrayLike
        Input current in pA, one value per step.
    v : float, default=-61.0
        Initial membrane potential in mV.
    epsilon : float, default=0.32
        Initial available energy, normalised.
    capacitance : float, default=100.0
        Membrane capacitance in pF.
    g_leak : float, default=9.0
        Leak conductance in nS.
    e_0 : float, default=-62.5
        Leak reversal potential in mV at the energy ``epsilon_0``.
    e_u : float, default=-58.5
        Leak reversal potential in mV without any energy.
    e_d : float, default=-40.0
        Potential in mV at which the voltage-dependent energy cost is one.
    e_f : float, default=-62.0
        Potential in mV at which the voltage-dependent energy cost is zero.
    v_threshold : float, default=-59.0
        Potential in mV above which the neuron spikes.
    v_reset : float, default=-62.0
        Potential in mV after a spike.
    alpha : float, default=1.0
        Energetic health.
    epsilon_0 : float, default=0.5
        Energy scale of the leak reversal potential and of the production.
    epsilon_c : float, default=0.18
        Energy above which the neuron can spike.
    delta : float, default=0.01
        Energy cost of a spike.
    tau_e : float, default=200.0
        Time constant of the energy in ms.
    dt : float, default=0.1
        Time step in ms.

    Returns
    -------
    dict[str, object]
        ``voltages``, ``epsilon`` and ``events`` after each step, ``v_final`` and ``epsilon_final``.
    """
    drive = finite_vector(currents, "currents")
    state = _KERNEL.require().EnergyLIFNeuronState(
        v,
        epsilon,
        capacitance,
        g_leak,
        e_0,
        e_u,
        e_d,
        e_f,
        v_threshold,
        v_reset,
        alpha,
        epsilon_0,
        epsilon_c,
        delta,
        tau_e,
        dt,
    )
    return _batch(_KERNEL.run("simulate", drive, state))


def simulate_sc_normalized_energy_lif(
    currents: npt.ArrayLike,
    *,
    v: float = -70.0,
    epsilon: float = 1.0,
    v_rest: float = -70.0,
    v_reset: float = -70.0,
    v_threshold: float = -50.0,
    tau_m: float = 10.0,
    tau_e: float = 500.0,
    alpha: float = 0.1,
    epsilon_0: float = 1.0,
    resistance: float = 1.0,
    dt: float = 1.0,
) -> dict[str, object]:
    """Run the normalised energy-gated LIF batch through the Julia kernel.

    A :class:`ValueError` says that the current is not one row of finite values or that the kernel
    refused the configuration, a :class:`FloatingPointError` that a computed state left its range.
    An :class:`ImportError` says that the host has no working Julia, a :class:`FileNotFoundError`
    that the source of the kernel is missing.

    Parameters
    ----------
    currents : npt.ArrayLike
        Input current, one value per step.
    v : float, default=-70.0
        Initial membrane potential in mV.
    epsilon : float, default=1.0
        Initial available energy, between zero and ``epsilon_0``.
    v_rest : float, default=-70.0
        Resting potential in mV.
    v_reset : float, default=-70.0
        Potential in mV after a spike.
    v_threshold : float, default=-50.0
        Potential in mV from which the neuron spikes.
    tau_m : float, default=10.0
        Time constant of the membrane in ms.
    tau_e : float, default=500.0
        Time constant of the energy in ms.
    alpha : float, default=0.1
        Energy cost of a spike.
    epsilon_0 : float, default=1.0
        Energy to which the neuron recovers.
    resistance : float, default=1.0
        Input resistance.
    dt : float, default=1.0
        Time step in ms.

    Returns
    -------
    dict[str, object]
        ``voltages``, ``epsilon`` and ``events`` after each step, ``v_final`` and ``epsilon_final``.
    """
    drive = finite_vector(currents, "currents")
    state = _SC_NORMALIZED_KERNEL.require().SCNormalizedEnergyLIFNeuronState(
        v,
        epsilon,
        v_rest,
        v_reset,
        v_threshold,
        tau_m,
        tau_e,
        alpha,
        epsilon_0,
        resistance,
        dt,
    )
    return _batch(_SC_NORMALIZED_KERNEL.run("simulate", drive, state))


__all__ = ["simulate_energy_lif", "simulate_sc_normalized_energy_lif"]
