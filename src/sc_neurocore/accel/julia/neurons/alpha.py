# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Alpha-synapse Julia facade

"""Dedicated Python facade for the maintained Julia alpha-synapse kernel."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.julia.neurons._runtime import KERNEL_DIR

_KERNEL = JuliaKernel(KERNEL_DIR / "alpha.jl", "AlphaAccel")
_ensure_loaded = _KERNEL.require


def simulate_alpha(
    v_init: float,
    a_exc_init: float,
    i_exc_init: float,
    a_inh_init: float,
    i_inh_init: float,
    v_rest: float,
    v_threshold: float,
    tau_v: float,
    tau_exc: float,
    tau_inh: float,
    dt: float,
    exc_current: npt.ArrayLike,
    inh_current: npt.ArrayLike,
) -> dict[str, npt.NDArray[np.float64] | float | int]:
    """Run the Julia exact-flow recurrence with typed failure translation."""
    exc_drive = finite_vector(exc_current, "exc_current")
    inh_drive = finite_vector(inh_current, "inh_current")
    size = exc_drive.size
    if inh_drive.size != size:
        raise ValueError("inh_current length mismatch")
    v_out = np.empty(size, dtype=np.float64)
    a_exc_out = np.empty(size, dtype=np.float64)
    i_exc_out = np.empty(size, dtype=np.float64)
    a_inh_out = np.empty(size, dtype=np.float64)
    i_inh_out = np.empty(size, dtype=np.float64)
    spikes_out = np.empty(size, dtype=np.float64)
    (
        v_final,
        a_exc_final,
        i_exc_final,
        a_inh_final,
        i_inh_final,
        spike_count,
    ) = _KERNEL.run(
        "simulate_alpha_b",
        v_init,
        a_exc_init,
        i_exc_init,
        a_inh_init,
        i_inh_init,
        v_rest,
        v_threshold,
        tau_v,
        tau_exc,
        tau_inh,
        dt,
        exc_drive,
        inh_drive,
        v_out,
        a_exc_out,
        i_exc_out,
        a_inh_out,
        i_inh_out,
        spikes_out,
    )
    return {
        "v": v_out,
        "a_exc": a_exc_out,
        "i_exc": i_exc_out,
        "a_inh": a_inh_out,
        "i_inh": i_inh_out,
        "spikes": spikes_out,
        "v_final": float(v_final),
        "a_exc_final": float(a_exc_final),
        "i_exc_final": float(i_exc_final),
        "a_inh_final": float(a_inh_final),
        "i_inh_final": float(i_inh_final),
        "spike_count": int(spike_count),
    }
