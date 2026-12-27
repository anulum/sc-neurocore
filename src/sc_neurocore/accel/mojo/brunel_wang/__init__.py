# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo wrapper of the Brunel-Wang pyramidal-cell batch

"""Typed ctypes facade for the Mojo shared library of the Brunel-Wang pyramidal-cell batch."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.batch_inputs import gate_vector, require_equal_lengths
from sc_neurocore.accel.batch_status import check_batch_status
from sc_neurocore.accel.mojo.isa_baseline import MOJO_TARGET_CPU
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.native_kernel import open_native_kernel

_KERNEL = open_native_kernel(
    Path(__file__).resolve().parent / "libbrunel_wang.so",
    "brunel_wang_simulate_c",
    [ctypes.c_int64, *([ctypes.c_double] * 17), *([ctypes.c_void_p] * 9)],
    build=(
        f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
        "-o libbrunel_wang.so brunel_wang.mojo"
    ),
    load=load_mojo_library,
)
_HAS_MOJO_BRUNEL_WANG = _KERNEL.available
_TRACE_KEYS = ("voltages", "refractory")
_FINAL_KEYS = ("v_final", "ref_final")


def simulate_brunel_wang(*args: Any) -> dict[str, object]:
    """Run the Brunel-Wang pyramidal-cell batch through the Mojo library.

    A :class:`ValueError` says that a gate trace is no row of finite, non-negative values or not as
    long as the others, or that the kernel refused the configuration, a :class:`FloatingPointError`
    that a computed state left its range. An :class:`ImportError` says that the Mojo library is
    missing or does not fit this host.

    Parameters
    ----------
    *args : Any
        The arguments by position, in this order:

        - ``v``: initial membrane potential in mV.
        - ``ref_remaining``: refractory time that is left at the start in ms.
        - ``v_rest``: leak reversal potential in mV.
        - ``v_reset``: potential in mV after a spike and during the refractory time.
        - ``v_threshold``: potential in mV from which the cell spikes.
        - ``tau_m``: time constant of the membrane in ms.
        - ``tau_ref``: refractory time after a spike in ms.
        - ``g_ampa_ext``: conductance of the external AMPA channels, in µS for ``c_m`` in nF.
        - ``g_ampa_rec``: conductance of the recurrent AMPA channels, in the same unit.
        - ``g_nmda``: conductance of the NMDA channels, in the same unit.
        - ``g_gaba``: conductance of the GABA channels, in the same unit.
        - ``v_ampa``: reversal potential of the AMPA channels in mV.
        - ``v_nmda``: reversal potential of the NMDA channels in mV.
        - ``v_gaba``: reversal potential of the GABA channels in mV.
        - ``c_m``: membrane capacitance.
        - ``mg_conc``: extracellular magnesium concentration in mM.
        - ``dt``: time step in ms.
        - ``ext``: summed gates of the external AMPA channels, one value per step.
        - ``ampa``: summed gates of the recurrent AMPA channels, one value per step.
        - ``nmda``: summed gates of the NMDA channels, one value per step.
        - ``gaba``: summed gates of the GABA channels, one value per step.

    Returns
    -------
    dict[str, object]
        ``voltages``, ``refractory`` and ``events`` after each step, ``v_final`` and ``ref_final``.
    """
    return _simulate_brunel_wang(*args)


def _simulate_brunel_wang(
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
    """Check the arguments of :func:`simulate_brunel_wang` and run the kernel."""
    inputs = {
        "ext": gate_vector(ext, "ext"),
        "ampa": gate_vector(ampa, "ampa"),
        "nmda": gate_vector(nmda, "nmda"),
        "gaba": gate_vector(gaba, "gaba"),
    }
    steps = require_equal_lengths(inputs)
    kernel = _KERNEL.require()
    traces = {key: np.empty(steps, dtype=np.float64) for key in _TRACE_KEYS}
    events = np.empty(steps, dtype=np.int64)
    finals = {key: ctypes.c_double() for key in _FINAL_KEYS}
    status = kernel(
        steps,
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
        *(values.ctypes.data for values in inputs.values()),
        *(values.ctypes.data for values in traces.values()),
        events.ctypes.data,
        *(ctypes.addressof(value) for value in finals.values()),
    )
    check_batch_status("brunel_wang_simulate_c", status)
    return {
        **traces,
        "events": events,
        **{key: value.value for key, value in finals.items()},
    }


__all__ = ["_HAS_MOJO_BRUNEL_WANG", "simulate_brunel_wang"]
