# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo batch of the source MAT(1) neuron

"""Call the Mojo library of the source MAT(1) neuron."""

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
    Path(__file__).resolve().parent / "libnon_resetting_lif.so",
    "non_resetting_lif_simulate_c",
    [ctypes.c_int64, *([ctypes.c_double] * 10), *([ctypes.c_void_p] * 8)],
    build=(
        f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
        "-o libnon_resetting_lif.so non_resetting_lif.mojo"
    ),
    load=load_mojo_library,
)
_HAS_MOJO_NON_RESETTING_LIF = _KERNEL.available


def simulate_non_resetting_lif(*args: Any) -> dict[str, object]:
    """Run one complete batch in Mojo.

    An :class:`ImportError` says why the library is absent and how to build it, a
    :class:`ValueError` that ``currents`` is not one row of finite numbers. A
    :class:`FloatingPointError` says that the kernel refused its configuration or a computed state.

    Parameters
    ----------
    *args : Any
        The arguments by position, in this order:

        - ``v``: initial voltage relative to rest.
        - ``theta``: initial threshold history.
        - ``refractory_remaining``: rest of the refractory interval at the start.
        - ``omega``: baseline of the threshold.
        - ``tau_m``: time constant of the membrane.
        - ``tau_theta``: time constant of the threshold history.
        - ``alpha``: increment of the threshold history at a spike.
        - ``resistance``: membrane resistance.
        - ``refractory_period``: length of the refractory interval.
        - ``dt``: time step.
        - ``currents``: input current, one value per step.

    Returns
    -------
    dict[str, object]
        The ``voltages``, ``theta``, ``refractory`` and ``events`` traces and the final states.
    """
    return _simulate_non_resetting_lif(*args)


def _simulate_non_resetting_lif(
    v: float,
    theta: float,
    refractory_remaining: float,
    omega: float,
    tau_m: float,
    tau_theta: float,
    alpha: float,
    resistance: float,
    refractory_period: float,
    dt: float,
    currents: npt.ArrayLike,
) -> dict[str, object]:
    """Check the arguments of :func:`simulate_non_resetting_lif` and run the kernel."""
    drive = finite_vector(currents, "currents")
    kernel = _KERNEL.require()
    traces: list[npt.NDArray[np.float64]] = [
        np.empty(drive.size, dtype=np.float64) for _ in range(3)
    ]
    events: npt.NDArray[np.int64] = np.empty(drive.size, dtype=np.int64)
    finals: list[npt.NDArray[np.float64]] = [np.empty(1, dtype=np.float64) for _ in range(3)]
    configuration = (
        v,
        theta,
        refractory_remaining,
        omega,
        tau_m,
        tau_theta,
        alpha,
        resistance,
        refractory_period,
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
        raise FloatingPointError(f"Mojo MAT(1) batch failed with status {status}")
    return {
        "voltages": traces[0],
        "theta": traces[1],
        "refractory": traces[2],
        "events": events,
        "v_final": float(finals[0][0]),
        "theta_final": float(finals[1][0]),
        "refractory_final": float(finals[2][0]),
    }


__all__ = ["_HAS_MOJO_NON_RESETTING_LIF", "simulate_non_resetting_lif"]
