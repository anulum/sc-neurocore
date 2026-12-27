# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia facades of the Benda–Herz and SC stochastic rate adaptation

"""Python entry points of the Julia kernels of the two rate-adaptation neurons."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.julia.neurons._runtime import KERNEL_DIR
from sc_neurocore.accel.state_refusals import value_refusals

_BENDA_HERZ = JuliaKernel(KERNEL_DIR / "benda_herz.jl", "BendaHerzAccel")
_SC_STOCHASTIC_RATE_ADAPTATION = JuliaKernel(
    KERNEL_DIR / "sc_stochastic_rate_adaptation.jl", "SCStochasticRateAdaptationAccel"
)
_ensure_benda_herz_loaded = _BENDA_HERZ.require
_ensure_sc_stochastic_rate_adaptation_loaded = _SC_STOCHASTIC_RATE_ADAPTATION.require


def simulate_benda_herz(
    currents: npt.ArrayLike,
    *,
    a: float = 0.0,
    phase: float = 0.0,
    onset_gain: float = 60.0,
    rheobase: float = 0.0,
    adaptation_slope: float = 0.1,
    tau_a: float = 100.0,
    dt: float = 0.1,
) -> dict[str, object]:
    """Run the Julia implementation of the Benda–Herz recurrence.

    A :class:`ValueError` says that the currents are no finite row, or that the kernel refuses the configuration or a
    state that it computes. An :class:`ImportError` says that the host has no working Julia, a
    :class:`FileNotFoundError` that the source of the kernel is missing.

    Parameters
    ----------
    currents : npt.ArrayLike
        Input current, one value per step.
    a : float, default=0.0
        Initial adaptation.
    phase : float, default=0.0
        Initial phase of the spike generator, from 0 to below 1.
    onset_gain : float, default=60.0
        Gain of the square-root onset curve, in hertz.
    rheobase : float, default=0.0
        Current at which the onset curve starts.
    adaptation_slope : float, default=0.1
        Steady-state adaptation for one hertz.
    tau_a : float, default=100.0
        Time constant of the adaptation, in milliseconds.
    dt : float, default=0.1
        Time step, in milliseconds.

    Returns
    -------
    dict[str, object]
        ``adaptation``, ``phases`` and ``events`` after each step, ``a_final`` and ``phase_final``.
    """
    drive = finite_vector(currents, "currents")
    configuration = (a, phase, onset_gain, rheobase, adaptation_slope, tau_a, dt)
    with value_refusals():
        result = _BENDA_HERZ.run("simulate", drive, *(float(value) for value in configuration))
    return {
        "adaptation": np.asarray(result.adaptation, dtype=np.float64),
        "phases": np.asarray(result.phases, dtype=np.float64),
        "events": np.asarray(result.events, dtype=np.int64),
        "a_final": float(result.state.a),
        "phase_final": float(result.state.phase),
    }


def simulate_sc_stochastic_rate_adaptation(
    currents: npt.ArrayLike,
    uniforms: npt.ArrayLike,
    *,
    a: float = 0.0,
    f_max: float = 200.0,
    beta: float = 0.1,
    i_half: float = 5.0,
    tau_a: float = 100.0,
    delta_a: float = 0.5,
    dt: float = 1.0,
) -> dict[str, object]:
    """Run the Julia implementation of the SC stochastic rate adaptation.

    An :class:`ImportError` says that the host has no working Julia, a :class:`FileNotFoundError` that the source of
    the kernel is missing.

    Parameters
    ----------
    currents : npt.ArrayLike
        Input current, one value per step.
    uniforms : npt.ArrayLike
        Random number of each step, from 0 to below 1.
    a : float, default=0.0
        Initial adaptation.
    f_max : float, default=200.0
        Largest rate, in hertz.
    beta : float, default=0.1
        Slope of the logistic onset curve.
    i_half : float, default=5.0
        Effective current at half of the largest rate.
    tau_a : float, default=100.0
        Time constant of the adaptation, in milliseconds.
    delta_a : float, default=0.5
        Adaptation gained for one hertz and millisecond.
    dt : float, default=1.0
        Time step, in milliseconds.

    Returns
    -------
    dict[str, object]
        ``adaptation`` and ``events`` after each step and ``a_final``.

    Raises
    ------
    ValueError
        If a trace is no finite row, the traces differ in length, or the kernel refuses the configuration, a uniform
        or a state that it computes.
    """
    drive = finite_vector(currents, "currents")
    randoms = finite_vector(uniforms, "uniforms")
    if randoms.size != drive.size:
        raise ValueError(f"currents and uniforms length mismatch: {drive.size} vs {randoms.size}")
    configuration = (a, f_max, beta, i_half, tau_a, delta_a, dt)
    with value_refusals():
        result = _SC_STOCHASTIC_RATE_ADAPTATION.run(
            "simulate_controlled",
            drive,
            randoms,
            *(float(value) for value in configuration),
        )
    return {
        "adaptation": np.asarray(result.adaptation, dtype=np.float64),
        "events": np.asarray(result.events, dtype=np.int64),
        "a_final": float(result.state.a),
    }


__all__ = ["simulate_benda_herz", "simulate_sc_stochastic_rate_adaptation"]
