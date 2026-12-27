# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia facade of the sigma-delta neurons

"""Python entry points of the Julia kernels of the sigma-delta neurons."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.julia.neurons._runtime import KERNEL_DIR

_KERNEL = JuliaKernel(KERNEL_DIR / "sigma_delta.jl", "SigmaDeltaAccel")
_ensure_sigma_delta_loaded = _KERNEL.require
_SC_KERNEL = JuliaKernel(
    KERNEL_DIR / "sc_sigma_delta_accumulator.jl", "SCSigmaDeltaAccumulatorAccel"
)
_ensure_sc_sigma_delta_accumulator_loaded = _SC_KERNEL.require


def simulate_sigma_delta(
    currents: npt.ArrayLike,
    *,
    sigma: float = 0.0,
    reconstruction: float = 0.0,
    delta: float = 1.0,
    tau_reconstruction: float = 10.0,
    dt: float = 0.1,
) -> dict[str, object]:
    """Run one complete batch of the sampled sigma-delta neuron in Julia.

    A :class:`FloatingPointError` says that a computed state left its range, a
    :class:`ValueError` that an argument was refused. An :class:`ImportError` says that the host
    has no working Julia, a :class:`FileNotFoundError` that the source of the kernel is missing.

    Parameters
    ----------
    currents : npt.ArrayLike
        Input current, one value per step.
    sigma : float, default=0.0
        Initial integral of the input.
    reconstruction : float, default=0.0
        Initial value of the feedback signal.
    delta : float, default=1.0
        Quantum that one event adds to the feedback signal.
    tau_reconstruction : float, default=10.0
        Time constant of the feedback signal.
    dt : float, default=0.1
        Time step.

    Returns
    -------
    dict[str, object]
        The ``sigma``, ``reconstruction`` and ``events`` traces and the final states.
    """
    drive = finite_vector(currents, "currents")
    state = _KERNEL.require().SigmaDeltaNeuronState(
        float(sigma),
        float(reconstruction),
        float(delta),
        float(tau_reconstruction),
        float(dt),
    )
    result = _KERNEL.run("simulate", drive, state)
    return {
        "sigma": np.asarray(result.sigma, dtype=np.float64),
        "reconstruction": np.asarray(result.reconstruction, dtype=np.float64),
        "events": np.asarray(result.events, dtype=np.int64),
        "sigma_final": float(result.state.sigma),
        "reconstruction_final": float(result.state.reconstruction),
    }


def simulate_sc_sigma_delta_accumulator(
    currents: npt.ArrayLike,
    *,
    sigma: float = 0.0,
    v_threshold: float = 1.0,
) -> dict[str, object]:
    """Run one complete batch of the SC sigma-delta accumulator neuron in Julia.

    A :class:`FloatingPointError` says that a computed state left its range, a
    :class:`ValueError` that an argument was refused. An :class:`ImportError` says that the host
    has no working Julia, a :class:`FileNotFoundError` that the source of the kernel is missing.

    Parameters
    ----------
    currents : npt.ArrayLike
        Input current, one value per step.
    sigma : float, default=0.0
        Initial value of the accumulator.
    v_threshold : float, default=1.0
        Threshold and quantum of one event.

    Returns
    -------
    dict[str, object]
        The ``sigma`` and ``events`` traces and the final state.
    """
    drive = finite_vector(currents, "currents")
    state = _SC_KERNEL.require().SCSigmaDeltaAccumulatorState(
        float(sigma),
        float(v_threshold),
    )
    result = _SC_KERNEL.run("simulate", drive, state)
    return {
        "sigma": np.asarray(result.sigma, dtype=np.float64),
        "events": np.asarray(result.events, dtype=np.int64),
        "sigma_final": float(result.state.sigma),
    }


__all__ = ["simulate_sc_sigma_delta_accumulator", "simulate_sigma_delta"]
