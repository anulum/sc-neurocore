# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo-backed Benda–Herz batch

"""Typed ctypes facade for the Mojo kernel of the Benda–Herz phase neuron."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.batch_status import check_batch_status
from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.mojo.isa_baseline import MOJO_TARGET_CPU
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.native_kernel import open_native_kernel
from sc_neurocore.accel.state_refusals import value_refusals

_KERNEL = open_native_kernel(
    Path(__file__).resolve().parent / "libbenda_herz.so",
    "benda_herz_simulate_c",
    [ctypes.c_int64, *([ctypes.c_double] * 7), *([ctypes.c_void_p] * 6)],
    build=(
        f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
        "-o libbenda_herz.so benda_herz_abi.mojo"
    ),
    load=load_mojo_library,
)
_HAS_MOJO_BENDA_HERZ = _KERNEL.available


def simulate_benda_herz(
    a: float,
    phase: float,
    onset_gain: float,
    rheobase: float,
    adaptation_slope: float,
    tau_a: float,
    dt: float,
    currents: npt.ArrayLike,
) -> dict[str, object]:
    """Run the Mojo implementation of the Benda–Herz recurrence.

    A :class:`ValueError` says that the currents are no finite row, or that the kernel refuses the configuration or a
    state that it computes. An :class:`ImportError` names the command that builds the library where this host does not
    have it.

    Parameters
    ----------
    a : float
        Initial adaptation.
    phase : float
        Initial phase of the spike generator, from 0 to below 1.
    onset_gain : float
        Gain of the square-root onset curve, in hertz.
    rheobase : float
        Current at which the onset curve starts.
    adaptation_slope : float
        Steady-state adaptation for one hertz.
    tau_a : float
        Time constant of the adaptation, in milliseconds.
    dt : float
        Time step, in milliseconds.
    currents : npt.ArrayLike
        Input current, one value per step.

    Returns
    -------
    dict[str, object]
        ``adaptation``, ``phases`` and ``events`` after each step, ``a_final`` and ``phase_final``.
    """
    drive = finite_vector(currents, "currents")
    kernel = _KERNEL.require()
    adaptation: npt.NDArray[np.float64] = np.empty(drive.size, dtype=np.float64)
    phases: npt.NDArray[np.float64] = np.empty(drive.size, dtype=np.float64)
    events: npt.NDArray[np.int64] = np.empty(drive.size, dtype=np.int64)
    a_final: npt.NDArray[np.float64] = np.empty(1, dtype=np.float64)
    phase_final: npt.NDArray[np.float64] = np.empty(1, dtype=np.float64)
    status = kernel(
        drive.size,
        a,
        phase,
        onset_gain,
        rheobase,
        adaptation_slope,
        tau_a,
        dt,
        drive.ctypes.data,
        adaptation.ctypes.data,
        phases.ctypes.data,
        events.ctypes.data,
        a_final.ctypes.data,
        phase_final.ctypes.data,
    )
    with value_refusals():
        check_batch_status("benda_herz_simulate_c", status, candidate="RK4 candidate")
    return {
        "adaptation": adaptation,
        "phases": phases,
        "events": events,
        "a_final": float(a_final[0]),
        "phase_final": float(phase_final[0]),
    }


__all__ = ["_HAS_MOJO_BENDA_HERZ", "simulate_benda_herz"]
