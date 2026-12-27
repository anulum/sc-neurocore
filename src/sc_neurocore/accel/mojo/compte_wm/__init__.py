# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo wrapper of the Compte pyramidal-cell batch

"""Typed ctypes facade for the Mojo shared library of the Compte pyramidal-cell batch."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.batch_inputs import event_vector, require_equal_lengths
from sc_neurocore.accel.batch_status import check_batch_status
from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.mojo.isa_baseline import MOJO_TARGET_CPU
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.native_kernel import open_native_kernel

_KERNEL = open_native_kernel(
    Path(__file__).resolve().parent / "libcompte_wm.so",
    "compte_wm_simulate_c",
    [ctypes.c_int64, *([ctypes.c_double] * 24), *([ctypes.c_void_p] * 17)],
    build=(
        f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
        "-o libcompte_wm.so compte_wm.mojo"
    ),
    load=load_mojo_library,
)
_HAS_MOJO_COMPTE_WM = _KERNEL.available
_TRACE_KEYS = ("voltages", "s_ampa", "s_nmda", "x_nmda", "s_gaba", "refractory")
_FINAL_KEYS = (
    "v_final",
    "s_ampa_final",
    "s_nmda_final",
    "x_nmda_final",
    "s_gaba_final",
    "ref_final",
)


def simulate_compte_wm(*args: Any) -> dict[str, object]:
    """Run the Compte pyramidal-cell batch through the Mojo library.

    A :class:`ValueError` says that a trace is no finite row, is not as long as the others or has
    events other than zero and one, or that the kernel refused the configuration, a
    :class:`FloatingPointError` that a computed state left its range. An :class:`ImportError` says
    that the Mojo library is missing or does not fit this host.

    Parameters
    ----------
    *args : Any
        The arguments by position, in this order:

        - ``v``: initial membrane potential in mV.
        - ``s_ampa``: initial gate of the external AMPA channels.
        - ``s_nmda``: initial open fraction of the recurrent NMDA channels.
        - ``x_nmda``: initial precursor of the NMDA channels.
        - ``s_gaba``: initial gate of the incoming GABAA channels.
        - ``ref_remaining``: refractory time that is left at the start in ms.
        - ``g_l``: leak conductance in µS.
        - ``g_ampa``: conductance of the external AMPA channels in µS.
        - ``g_nmda``: conductance of the recurrent NMDA channels in µS.
        - ``g_gaba``: conductance of the incoming GABAA channels in µS.
        - ``e_l``: leak reversal potential in mV.
        - ``e_exc``: reversal potential of the AMPA and NMDA channels in mV.
        - ``e_inh``: reversal potential of the GABAA channels in mV.
        - ``c_m``: membrane capacitance in nF.
        - ``mg``: extracellular magnesium concentration in mM.
        - ``tau_ampa``: decay time of the AMPA gate in ms.
        - ``tau_nmda``: decay time of the NMDA open fraction in ms.
        - ``tau_x``: decay time of the NMDA precursor in ms.
        - ``tau_gaba``: decay time of the GABAA gate in ms.
        - ``alpha_nmda``: saturation rate of the NMDA channels per ms.
        - ``v_threshold``: potential in mV from which the cell spikes.
        - ``v_reset``: potential in mV after a spike and during the refractory time.
        - ``tau_ref``: refractory time after a spike in ms.
        - ``dt``: time step in ms.
        - ``currents``: direct somatic current in nA, one value per step.
        - ``recurrent_events``: recurrent excitatory events, zero or one for each step.
        - ``external_events``: external excitatory events, zero or one for each step.
        - ``inhibitory_events``: inhibitory events, zero or one for each step.

    Returns
    -------
    dict[str, object]
        Six state traces and ``events`` after each step, and the six final states.
    """
    return _simulate_compte_wm(*args)


def _simulate_compte_wm(
    v: float,
    s_ampa: float,
    s_nmda: float,
    x_nmda: float,
    s_gaba: float,
    ref_remaining: float,
    g_l: float,
    g_ampa: float,
    g_nmda: float,
    g_gaba: float,
    e_l: float,
    e_exc: float,
    e_inh: float,
    c_m: float,
    mg: float,
    tau_ampa: float,
    tau_nmda: float,
    tau_x: float,
    tau_gaba: float,
    alpha_nmda: float,
    v_threshold: float,
    v_reset: float,
    tau_ref: float,
    dt: float,
    currents: npt.ArrayLike,
    recurrent_events: npt.ArrayLike,
    external_events: npt.ArrayLike,
    inhibitory_events: npt.ArrayLike,
) -> dict[str, object]:
    """Check the arguments of :func:`simulate_compte_wm` and run the kernel."""
    inputs = {
        "currents": finite_vector(currents, "currents"),
        "recurrent_events": event_vector(recurrent_events, "recurrent_events"),
        "external_events": event_vector(external_events, "external_events"),
        "inhibitory_events": event_vector(inhibitory_events, "inhibitory_events"),
    }
    steps = require_equal_lengths(inputs)
    kernel = _KERNEL.require()
    traces = {key: np.empty(steps, dtype=np.float64) for key in _TRACE_KEYS}
    events = np.empty(steps, dtype=np.int64)
    finals = {key: ctypes.c_double() for key in _FINAL_KEYS}
    status = kernel(
        steps,
        v,
        s_ampa,
        s_nmda,
        x_nmda,
        s_gaba,
        ref_remaining,
        g_l,
        g_ampa,
        g_nmda,
        g_gaba,
        e_l,
        e_exc,
        e_inh,
        c_m,
        mg,
        tau_ampa,
        tau_nmda,
        tau_x,
        tau_gaba,
        alpha_nmda,
        v_threshold,
        v_reset,
        tau_ref,
        dt,
        *(values.ctypes.data for values in inputs.values()),
        *(values.ctypes.data for values in traces.values()),
        events.ctypes.data,
        *(ctypes.addressof(value) for value in finals.values()),
    )
    check_batch_status("compte_wm_simulate_c", status)
    return {
        **traces,
        "events": events,
        **{key: value.value for key, value in finals.items()},
    }


__all__ = ["_HAS_MOJO_COMPTE_WM", "simulate_compte_wm"]
