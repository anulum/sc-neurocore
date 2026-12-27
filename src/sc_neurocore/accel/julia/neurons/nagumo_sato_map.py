# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — dedicated Julia Nagumo–Sato facade

"""Python facade for the maintained Julia Nagumo–Sato kernel."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.julia.neurons._runtime import KERNEL_DIR

_KERNEL = JuliaKernel(KERNEL_DIR / "nagumo_sato_map_neuron.jl", "NagumoSatoMapNeuronAccel")
_ensure_loaded = _KERNEL.require


def simulate_nagumo_sato_map(
    y: float,
    k: float,
    alpha: float,
    bias: float,
    current: npt.ArrayLike,
) -> dict[str, object]:
    """Run a checked Julia batch and translate typed numerical failures."""
    drive = finite_vector(current, "current")
    traces = [np.empty(drive.size, dtype=np.float64) for _ in range(3)]
    y_final, x_final, spike_count = _KERNEL.run(
        "simulate_nagumo_sato_map_b", y, k, alpha, bias, drive, *traces
    )
    return {
        "y": traces[0],
        "x": traces[1],
        "spikes": traces[2],
        "y_final": float(y_final),
        "x_final": float(x_final),
        "spike_count": int(spike_count),
    }


__all__ = ["simulate_nagumo_sato_map"]
