# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo batch of the SC adaptive non-resetting LIF neuron

"""Call the Mojo library of the SC adaptive non-resetting LIF neuron."""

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
    Path(__file__).resolve().parent / "libsc_non_resetting_adaptive_lif.so",
    "sc_non_resetting_adaptive_lif_simulate_c",
    [ctypes.c_int64, *([ctypes.c_double] * 9), *([ctypes.c_void_p] * 6)],
    build=(
        f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
        "-o libsc_non_resetting_adaptive_lif.so sc_non_resetting_adaptive_lif.mojo"
    ),
    load=load_mojo_library,
)
_HAS_MOJO_SC_NON_RESETTING_ADAPTIVE_LIF = _KERNEL.available


def simulate_sc_non_resetting_adaptive_lif(*args: Any) -> dict[str, object]:
    """Run one complete batch in Mojo.

    An :class:`ImportError` says why the library is absent and how to build it, a
    :class:`ValueError` that ``currents`` is not one row of finite numbers. A
    :class:`FloatingPointError` says that the kernel refused its configuration or a computed state.

    Parameters
    ----------
    *args : Any
        The arguments by position, in this order:

        - ``v``: initial voltage.
        - ``theta``: initial threshold.
        - ``v_rest``: resting voltage.
        - ``theta_rest``: resting threshold.
        - ``delta_theta``: increment of the threshold at a spike.
        - ``tau_m``: time constant of the membrane.
        - ``tau_theta``: time constant of the threshold.
        - ``r_m``: membrane resistance.
        - ``dt``: time step.
        - ``currents``: input current, one value per step.

    Returns
    -------
    dict[str, object]
        The ``voltages``, ``theta`` and ``events`` traces and the final states.
    """
    return _simulate_sc_non_resetting_adaptive_lif(*args)


def _simulate_sc_non_resetting_adaptive_lif(
    v: float,
    theta: float,
    v_rest: float,
    theta_rest: float,
    delta_theta: float,
    tau_m: float,
    tau_theta: float,
    r_m: float,
    dt: float,
    currents: npt.ArrayLike,
) -> dict[str, object]:
    """Check the arguments of :func:`simulate_sc_non_resetting_adaptive_lif` and run the kernel."""
    drive = finite_vector(currents, "currents")
    kernel = _KERNEL.require()
    traces: list[npt.NDArray[np.float64]] = [
        np.empty(drive.size, dtype=np.float64) for _ in range(2)
    ]
    events: npt.NDArray[np.int64] = np.empty(drive.size, dtype=np.int64)
    finals: list[npt.NDArray[np.float64]] = [np.empty(1, dtype=np.float64) for _ in range(2)]
    configuration = (
        v,
        theta,
        v_rest,
        theta_rest,
        delta_theta,
        tau_m,
        tau_theta,
        r_m,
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
        raise FloatingPointError(f"Mojo SC adaptive LIF batch failed with status {status}")
    return {
        "voltages": traces[0],
        "theta": traces[1],
        "events": events,
        "v_final": float(finals[0][0]),
        "theta_final": float(finals[1][0]),
    }


__all__ = ["_HAS_MOJO_SC_NON_RESETTING_ADAPTIVE_LIF", "simulate_sc_non_resetting_adaptive_lif"]
