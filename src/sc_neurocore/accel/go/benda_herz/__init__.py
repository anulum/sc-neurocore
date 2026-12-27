# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Go-backed Benda–Herz batch

"""Step the Go kernel of the Benda–Herz phase neuron through a trace of currents."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.native_kernel import open_native_kernel
from sc_neurocore.utils.released_names import released_names


class _Step(ctypes.Structure):
    """What the kernel returns for one step: the next state, the event and a status of 0 or -1."""

    _fields_ = [
        ("a", ctypes.c_double),
        ("phase", ctypes.c_double),
        ("event", ctypes.c_int32),
        ("status", ctypes.c_int32),
    ]


_KERNEL = open_native_kernel(
    Path(__file__).resolve().parent / "libbenda_herz.so",
    "benda_herz_step",
    [ctypes.c_double] * 8,
    build="go build -buildmode=c-shared -o libbenda_herz.so .",
    restype=_Step,
)
_HAS_GO_BENDA_HERZ = _KERNEL.available

library: ctypes.CDLL | None
__getattr__ = released_names(
    __name__,
    {"library": (lambda: _KERNEL.library, "Call simulate_benda_herz, which uses the library.")},
)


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
    """Run the Go implementation of the Benda–Herz recurrence.

    An :class:`ImportError` names the command that builds the library where this host does not have it.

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

    Raises
    ------
    ValueError
        If the currents are no finite row, or the kernel refuses the configuration or a state that it computes.
    """
    drive = finite_vector(currents, "currents")
    step = _KERNEL.require()
    adaptation: npt.NDArray[np.float64] = np.empty(drive.size, dtype=np.float64)
    phases: npt.NDArray[np.float64] = np.empty(drive.size, dtype=np.float64)
    events: npt.NDArray[np.int64] = np.empty(drive.size, dtype=np.int64)
    for index, current in enumerate(drive.tolist()):
        out = step(a, phase, onset_gain, rheobase, adaptation_slope, tau_a, dt, current)
        if out.status != 0:
            raise ValueError(f"benda_herz_step rejected the transition of step {index}")
        a, phase = out.a, out.phase
        adaptation[index], phases[index], events[index] = a, phase, out.event
    return {
        "adaptation": adaptation,
        "phases": phases,
        "events": events,
        "a_final": a,
        "phase_final": phase,
    }


__all__ = ["_HAS_GO_BENDA_HERZ", "simulate_benda_herz"]
