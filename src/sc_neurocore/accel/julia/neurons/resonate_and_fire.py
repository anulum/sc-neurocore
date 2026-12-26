# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia facade of the resonate-and-fire model

"""Python entry point of the Julia kernel of the resonate-and-fire neuron."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.julia.neurons._runtime import KERNEL_DIR

_KERNEL = JuliaKernel(KERNEL_DIR / "resonate_and_fire.jl", "ResonateAndFireAccel")
_ensure_resonate_and_fire_loaded = _KERNEL.require


def simulate_resonate_and_fire(
    x_init: float,
    y_init: float,
    b: float,
    omega: float,
    threshold: float,
    dt: float,
    current: npt.ArrayLike,
) -> dict[str, npt.NDArray[np.float64] | float | int]:
    """Run the Julia exact-flow recurrence with typed failure translation.

    A :class:`ValueError` says that the configuration or the drive was refused,
    a :class:`FloatingPointError` that the recurrence reached an invalid state.
    An :class:`ImportError` says that the host has no working Julia, a
    :class:`FileNotFoundError` that the source of the kernel is missing.

    Parameters
    ----------
    x_init : float
        Initial current-like state.
    y_init : float
        Initial voltage-like state.
    b : float
        Radial damping or growth coefficient.
    omega : float
        Angular resonance frequency.
    threshold : float
        Spike threshold on the voltage-like state.
    dt : float
        Sampling interval of the drive.
    current : npt.ArrayLike
        Drive, one finite value per step.

    Returns
    -------
    dict[str, npt.NDArray[np.float64] | float | int]
        Both state traces, the spike trace, both final states and the number of spikes.
    """
    drive = finite_vector(current, "current")
    x_out = np.empty(drive.size, dtype=np.float64)
    y_out = np.empty(drive.size, dtype=np.float64)
    spikes_out = np.empty(drive.size, dtype=np.float64)
    x_final, y_final, spike_count = _KERNEL.run(
        "simulate_resonate_and_fire_b",
        x_init,
        y_init,
        b,
        omega,
        threshold,
        dt,
        drive,
        x_out,
        y_out,
        spikes_out,
    )
    return {
        "x": x_out,
        "y": y_out,
        "spikes": spikes_out,
        "x_final": float(x_final),
        "y_final": float(y_final),
        "spike_count": int(spike_count),
    }


__all__ = ["simulate_resonate_and_fire"]
