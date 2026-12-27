# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo-backed McKean batch

"""Typed ctypes facade for the Mojo kernel of the McKean neuron."""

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
    Path(__file__).resolve().parent / "libmckean.so",
    "mckean_simulate_c",
    [ctypes.c_int64, *([ctypes.c_double] * 7), *([ctypes.c_void_p] * 6)],
    build=(
        f"mojo build -I ../kernels --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
        "-o libmckean.so mckean_abi.mojo"
    ),
    load=load_mojo_library,
)
_HAS_MOJO_MCKEAN = _KERNEL.available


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
    """Run the Mojo implementation of the McKean recurrence.

    A :class:`ValueError` says that the currents are no finite row, or that the kernel refuses the configuration or a
    state that it computes. An :class:`ImportError` names the command that builds the library where this host does not
    have it.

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
    """
    drive = finite_vector(currents, "currents")
    kernel = _KERNEL.require()
    voltages: npt.NDArray[np.float64] = np.empty(drive.size, dtype=np.float64)
    recovery: npt.NDArray[np.float64] = np.empty(drive.size, dtype=np.float64)
    events: npt.NDArray[np.int64] = np.empty(drive.size, dtype=np.int64)
    v_final: npt.NDArray[np.float64] = np.empty(1, dtype=np.float64)
    w_final: npt.NDArray[np.float64] = np.empty(1, dtype=np.float64)
    status = kernel(
        drive.size,
        v,
        w,
        a,
        lambda_,
        mu,
        b,
        dt,
        drive.ctypes.data,
        voltages.ctypes.data,
        recovery.ctypes.data,
        events.ctypes.data,
        v_final.ctypes.data,
        w_final.ctypes.data,
    )
    with value_refusals():
        check_batch_status("mckean_simulate_c", status, candidate="RK4 candidate")
    return {
        "voltages": voltages,
        "recovery": recovery,
        "events": events,
        "v_final": float(v_final[0]),
        "w_final": float(w_final[0]),
    }


__all__ = ["_HAS_MOJO_MCKEAN", "simulate_mckean"]
