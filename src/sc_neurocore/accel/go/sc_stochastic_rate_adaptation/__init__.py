# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Go-backed batch of the SC stochastic rate adaptation

"""Step the Go kernel of the SC stochastic rate adaptation through traces of currents and uniforms."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.native_kernel import open_native_kernel
from sc_neurocore.utils.released_names import released_names


class _Step(ctypes.Structure):
    """What the kernel returns for one step: the next adaptation, the event and a status of 0 or -1."""

    _fields_ = [
        ("a", ctypes.c_double),
        ("event", ctypes.c_int32),
        ("status", ctypes.c_int32),
    ]


_KERNEL = open_native_kernel(
    Path(__file__).resolve().parent / "libsc_stochastic_rate_adaptation.so",
    "sc_sra_step",
    [ctypes.c_double] * 9,
    build="go build -buildmode=c-shared -o libsc_stochastic_rate_adaptation.so .",
    restype=_Step,
)
_HAS_GO_SC_STOCHASTIC_RATE_ADAPTATION = _KERNEL.available

library: ctypes.CDLL | None
__getattr__ = released_names(
    __name__,
    {
        "library": (
            lambda: _KERNEL.library,
            "Call simulate_sc_stochastic_rate_adaptation, which uses the library.",
        )
    },
)


def simulate_sc_stochastic_rate_adaptation(
    a: float,
    f_max: float,
    beta: float,
    i_half: float,
    tau_a: float,
    delta_a: float,
    dt: float,
    currents: npt.ArrayLike,
    uniforms: npt.ArrayLike,
) -> dict[str, object]:
    """Run the Go implementation of the SC stochastic rate adaptation.

    An :class:`ImportError` names the command that builds the library where this host does not have it.

    Parameters
    ----------
    a : float
        Initial adaptation.
    f_max : float
        Largest rate, in hertz.
    beta : float
        Slope of the logistic onset curve.
    i_half : float
        Effective current at half of the largest rate.
    tau_a : float
        Time constant of the adaptation, in milliseconds.
    delta_a : float
        Adaptation gained for one hertz and millisecond.
    dt : float
        Time step, in milliseconds.
    currents : npt.ArrayLike
        Input current, one value per step.
    uniforms : npt.ArrayLike
        Random number of each step, from 0 to below 1.

    Returns
    -------
    dict[str, object]
        ``adaptation`` and ``events`` after each step and ``a_final``.

    Raises
    ------
    ValueError
        If a trace is no finite row, the traces differ in length, or the kernel refuses the configuration, a uniform
        or a state that it computes.
    """
    drive = finite_vector(currents, "currents")
    randoms = finite_vector(uniforms, "uniforms")
    if randoms.size != drive.size:
        raise ValueError(f"currents and uniforms length mismatch: {drive.size} vs {randoms.size}")
    step = _KERNEL.require()
    adaptation: npt.NDArray[np.float64] = np.empty(drive.size, dtype=np.float64)
    events: npt.NDArray[np.int64] = np.empty(drive.size, dtype=np.int64)
    for index, (current, uniform) in enumerate(zip(drive.tolist(), randoms.tolist(), strict=True)):
        out = step(a, f_max, beta, i_half, tau_a, delta_a, dt, current, uniform)
        if out.status != 0:
            raise ValueError(f"sc_sra_step rejected the transition of step {index}")
        a = out.a
        adaptation[index], events[index] = a, out.event
    return {"adaptation": adaptation, "events": events, "a_final": a}


__all__ = [
    "_HAS_GO_SC_STOCHASTIC_RATE_ADAPTATION",
    "simulate_sc_stochastic_rate_adaptation",
]
