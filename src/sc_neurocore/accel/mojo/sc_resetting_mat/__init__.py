# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo batch of the SC resetting-MAT neuron

"""Call the Mojo library of the SC resetting-MAT neuron."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.mojo.isa_baseline import MOJO_TARGET_CPU
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.native_kernel import open_native_kernel

_KERNEL = open_native_kernel(
    Path(__file__).resolve().parent / "libsc_resetting_mat.so",
    "sc_resetting_mat_simulate_c",
    [ctypes.c_int64, *([ctypes.c_double] * 13), *([ctypes.c_void_p] * 8)],
    build=(
        f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
        "-o libsc_resetting_mat.so sc_resetting_mat.mojo"
    ),
    load=load_mojo_library,
)
_HAS_MOJO_SC_RESETTING_MAT = _KERNEL.available


def simulate_sc_resetting_mat(*args: Any) -> dict[str, object]:
    """Run one complete batch in Mojo.

    An :class:`ImportError` says why the library is absent and how to build it, a
    :class:`ValueError` that ``currents`` is not one row of finite numbers. A
    :class:`FloatingPointError` says that the kernel refused its configuration or a computed state.

    Parameters
    ----------
    *args : Any
        The arguments by position, in this order:

        - ``v``: initial voltage.
        - ``theta1``: initial fast threshold history.
        - ``theta2``: initial slow threshold history.
        - ``v_rest``: resting voltage.
        - ``v_reset``: voltage after a spike.
        - ``v_threshold_base``: baseline of the threshold.
        - ``tau_m``: time constant of the membrane.
        - ``tau_1``: time constant of the fast threshold history.
        - ``tau_2``: time constant of the slow threshold history.
        - ``h1``: increment of the fast threshold history at a spike.
        - ``h2``: increment of the slow threshold history at a spike.
        - ``resistance``: membrane resistance.
        - ``dt``: time step.
        - ``currents``: input current, one value per step.

    Returns
    -------
    dict[str, object]
        The ``voltages``, ``theta1``, ``theta2`` and ``events`` traces and the final states.
    """
    return _simulate_sc_resetting_mat(*args)


def _simulate_sc_resetting_mat(
    v: float,
    theta1: float,
    theta2: float,
    v_rest: float,
    v_reset: float,
    v_threshold_base: float,
    tau_m: float,
    tau_1: float,
    tau_2: float,
    h1: float,
    h2: float,
    resistance: float,
    dt: float,
    currents: npt.ArrayLike,
) -> dict[str, object]:
    """Check the arguments of :func:`simulate_sc_resetting_mat` and run the kernel."""
    drive = finite_vector(currents, "currents")
    kernel = _KERNEL.require()
    traces: list[npt.NDArray[np.float64]] = [
        np.empty(drive.size, dtype=np.float64) for _ in range(3)
    ]
    events: npt.NDArray[np.int64] = np.empty(drive.size, dtype=np.int64)
    finals: list[npt.NDArray[np.float64]] = [np.empty(1, dtype=np.float64) for _ in range(3)]
    configuration = (
        v,
        theta1,
        theta2,
        v_rest,
        v_reset,
        v_threshold_base,
        tau_m,
        tau_1,
        tau_2,
        h1,
        h2,
        resistance,
        dt,
    )
    status = kernel(
        drive.size,
        *(float(value) for value in configuration),
        drive.ctypes.data,
        *(trace.ctypes.data for trace in traces),
        events.ctypes.data,
        *(final.ctypes.data for final in finals),
    )
    if status != 0:
        raise FloatingPointError(f"Mojo SC resetting-MAT batch failed with status {status}")
    return {
        "voltages": traces[0],
        "theta1": traces[1],
        "theta2": traces[2],
        "events": events,
        "v_final": float(finals[0][0]),
        "theta1_final": float(finals[1][0]),
        "theta2_final": float(finals[2][0]),
    }


__all__ = ["_HAS_MOJO_SC_RESETTING_MAT", "simulate_sc_resetting_mat"]
