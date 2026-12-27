# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Go-backed McKean batch

"""Step the Go kernel of the McKean neuron through a trace of currents."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.native_kernel import open_native_kernel


class _Step(ctypes.Structure):
    """What the kernel returns for one step: the next state, the event and a status of 0 or -1."""

    _fields_ = [
        ("v", ctypes.c_double),
        ("w", ctypes.c_double),
        ("event", ctypes.c_int32),
        ("status", ctypes.c_int32),
    ]


_KERNEL = open_native_kernel(
    Path(__file__).resolve().parent / "libmckean.so",
    "mckean_step",
    [ctypes.c_double] * 8,
    build="go build -buildmode=c-shared -o libmckean.so .",
    restype=_Step,
)
_HAS_GO_MCKEAN = _KERNEL.available


def simulate_mckean(
    v: float,
    w: float,
    a: float,
    lambda_: float,
    mu: float,
    b: float,
    dt: float,
    currents: npt.ArrayLike,
) -> dict[str, object]:
    """Run the Go implementation of the McKean recurrence.

    An :class:`ImportError` names the command that builds the library where this host does not have it.

    Parameters
    ----------
    v : float
        Initial voltage, within 1e6 of zero.
    w : float
        Initial recovery, within 1e6 of zero.
    a : float
        Voltage of the switching line.
    lambda_ : float
        Decay rate of the voltage.
    mu : float
        Drive above the switching line, more than ``lambda_ * a``.
    b : float
        Rate of the recovery.
    dt : float
        Time step, at most 1.
    currents : npt.ArrayLike
        Input current, one value per step.

    Returns
    -------
    dict[str, object]
        ``voltages``, ``recovery`` and ``events`` after each step, ``v_final`` and ``w_final``.

    Raises
    ------
    ValueError
        If the currents are no finite row, or the kernel refuses the configuration or a state that it computes.
    """
    drive = finite_vector(currents, "currents")
    step = _KERNEL.require()
    voltages: npt.NDArray[np.float64] = np.empty(drive.size, dtype=np.float64)
    recovery: npt.NDArray[np.float64] = np.empty(drive.size, dtype=np.float64)
    events: npt.NDArray[np.int64] = np.empty(drive.size, dtype=np.int64)
    for index, current in enumerate(drive.tolist()):
        out = step(v, w, a, lambda_, mu, b, dt, current)
        if out.status != 0:
            raise ValueError(f"mckean_step rejected the transition of step {index}")
        v, w = out.v, out.w
        voltages[index], recovery[index], events[index] = v, w, out.event
    return {
        "voltages": voltages,
        "recovery": recovery,
        "events": events,
        "v_final": v,
        "w_final": w,
    }


__all__ = ["_HAS_GO_MCKEAN", "simulate_mckean"]
