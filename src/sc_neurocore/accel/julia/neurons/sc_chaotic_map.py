# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — dedicated Julia facade for the SC two-state chaotic map
"""Run the two-state chaotic map of the project in Julia."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.julia.neurons._runtime import KERNEL_DIR

_KERNEL = JuliaKernel(KERNEL_DIR / "sc_chaotic_map_neuron.jl", "SCChaoticMapNeuronAccel")
_ensure_loaded = _KERNEL.require


def simulate_sc_chaotic_map(
    x: float,
    y: float,
    k_f: float,
    k_s: float,
    alpha: float,
    delta: float,
    x_threshold: float,
    current: npt.ArrayLike,
) -> dict[str, object]:
    """Run a checked Julia batch and translate typed numerical failures."""
    drive = finite_vector(current, "current")
    result = _KERNEL.run(
        "simulate_sc_chaotic_map", x, y, k_f, k_s, alpha, delta, x_threshold, drive
    )
    return {
        "x": np.asarray(result[0], dtype=np.float64),
        "y": np.asarray(result[1], dtype=np.float64),
        "spikes": np.asarray(result[2], dtype=np.float64),
        "x_final": float(result[3]),
        "y_final": float(result[4]),
        "spike_count": int(result[5]),
    }


__all__ = ["simulate_sc_chaotic_map"]
