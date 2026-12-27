# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — dedicated Julia SC adaptive-map facade

"""Python facade for the maintained Julia SC adaptive-map kernel."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.julia.neurons._runtime import KERNEL_DIR

_KERNEL = JuliaKernel(
    KERNEL_DIR / "sc_adaptive_threshold_map_neuron.jl", "SCAdaptiveThresholdMapNeuronAccel"
)
_ensure_loaded = _KERNEL.require


def simulate_sc_adaptive_threshold_map(
    x: float,
    theta: float,
    k: float,
    beta: float,
    gamma: float,
    theta_spike: float,
    x_threshold: float,
    current: npt.ArrayLike,
) -> dict[str, object]:
    """Run a checked Julia batch and translate typed numerical failures."""
    drive = finite_vector(current, "current")
    traces = [np.empty(drive.size, dtype=np.float64) for _ in range(3)]
    x_final, theta_final, spike_count = _KERNEL.run(
        "simulate_sc_adaptive_threshold_map_b",
        x,
        theta,
        k,
        beta,
        gamma,
        theta_spike,
        x_threshold,
        drive,
        *traces,
    )
    return {
        "x": traces[0],
        "theta": traces[1],
        "spikes": traces[2],
        "x_final": float(x_final),
        "theta_final": float(theta_final),
        "spike_count": int(spike_count),
    }


__all__ = ["simulate_sc_adaptive_threshold_map"]
