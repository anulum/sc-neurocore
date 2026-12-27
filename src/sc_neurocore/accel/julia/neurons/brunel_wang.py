# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia facade of the Brunel-Wang pyramidal-cell batch

"""Python entry point of the Julia kernel of the Brunel-Wang pyramidal-cell batch."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.batch_inputs import gate_vector, require_equal_lengths
from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.julia.neurons._runtime import KERNEL_DIR

_KERNEL = JuliaKernel(KERNEL_DIR / "brunel_wang.jl", "BrunelWangAccel")
_ensure_brunel_wang_loaded = _KERNEL.require
_TRACE_KEYS = ("voltages", "refractory")
_FINAL_KEYS = ("v_final", "ref_final")


def simulate_brunel_wang(
    v: float,
    ref_remaining: float,
    v_rest: float,
    v_reset: float,
    v_threshold: float,
    tau_m: float,
    tau_ref: float,
    g_ampa_ext: float,
    g_ampa_rec: float,
    g_nmda: float,
    g_gaba: float,
    v_ampa: float,
    v_nmda: float,
    v_gaba: float,
    c_m: float,
    mg_conc: float,
    dt: float,
    ext: npt.ArrayLike,
    ampa: npt.ArrayLike,
    nmda: npt.ArrayLike,
    gaba: npt.ArrayLike,
) -> dict[str, object]:
    """Run the Brunel-Wang pyramidal-cell batch through the Julia kernel.

    A :class:`ValueError` says that a gate trace is no row of finite, non-negative values or not as
    long as the others, or that the kernel refused the configuration, a :class:`FloatingPointError`
    that a computed state left its range. An :class:`ImportError` says that the host has no working
    Julia, a :class:`FileNotFoundError` that the source of the kernel is missing.

    Parameters
    ----------
    v : float
        Initial membrane potential in mV.
    ref_remaining : float
        Refractory time that is left at the start in ms.
    v_rest : float
        Leak reversal potential in mV.
    v_reset : float
        Potential in mV after a spike and during the refractory time.
    v_threshold : float
        Potential in mV from which the cell spikes.
    tau_m : float
        Time constant of the membrane in ms.
    tau_ref : float
        Refractory time after a spike in ms.
    g_ampa_ext : float
        Conductance of the external AMPA channels, in µS for ``c_m`` in nF.
    g_ampa_rec : float
        Conductance of the recurrent AMPA channels, in the same unit.
    g_nmda : float
        Conductance of the NMDA channels, in the same unit.
    g_gaba : float
        Conductance of the GABA channels, in the same unit.
    v_ampa : float
        Reversal potential of the AMPA channels in mV.
    v_nmda : float
        Reversal potential of the NMDA channels in mV.
    v_gaba : float
        Reversal potential of the GABA channels in mV.
    c_m : float
        Membrane capacitance.
    mg_conc : float
        Extracellular magnesium concentration in mM.
    dt : float
        Time step in ms.
    ext : npt.ArrayLike
        Summed gates of the external AMPA channels, one value per step.
    ampa : npt.ArrayLike
        Summed gates of the recurrent AMPA channels, one value per step.
    nmda : npt.ArrayLike
        Summed gates of the NMDA channels, one value per step.
    gaba : npt.ArrayLike
        Summed gates of the GABA channels, one value per step.

    Returns
    -------
    dict[str, object]
        ``voltages``, ``refractory`` and ``events`` after each step, ``v_final`` and ``ref_final``.
    """
    inputs = {
        "ext": gate_vector(ext, "ext"),
        "ampa": gate_vector(ampa, "ampa"),
        "nmda": gate_vector(nmda, "nmda"),
        "gaba": gate_vector(gaba, "gaba"),
    }
    steps = require_equal_lengths(inputs)
    traces = {key: np.empty(steps, dtype=np.float64) for key in _TRACE_KEYS}
    events = np.empty(steps, dtype=np.int64)
    finals = _KERNEL.run(
        "simulate_brunel_wang_b",
        v,
        ref_remaining,
        v_rest,
        v_reset,
        v_threshold,
        tau_m,
        tau_ref,
        g_ampa_ext,
        g_ampa_rec,
        g_nmda,
        g_gaba,
        v_ampa,
        v_nmda,
        v_gaba,
        c_m,
        mg_conc,
        dt,
        *inputs.values(),
        *traces.values(),
        events,
    )
    return {
        **traces,
        "events": events,
        **{key: float(value) for key, value in zip(_FINAL_KEYS, finals, strict=True)},
    }


__all__ = ["simulate_brunel_wang"]
