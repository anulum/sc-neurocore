# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo-backed Jansen–Rit equation-(6) batch

"""Typed ctypes facade for the Mojo Jansen–Rit shared library."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import finite_vector
from sc_neurocore.accel.mojo.isa_baseline import MOJO_TARGET_CPU
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.native_kernel import open_native_kernel
from sc_neurocore.neurons.models.jansen_rit import JansenRitResult

_KERNEL = open_native_kernel(
    Path(__file__).resolve().parent / "libjansen_rit.so",
    "jansen_rit_simulate_c",
    [
        ctypes.c_int64,
        *([ctypes.c_double] * 15),
        *([ctypes.c_void_p] * 14),
    ],
    build=(
        f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
        "-o libjansen_rit.so jansen_rit.mojo"
    ),
    load=load_mojo_library,
)
_HAS_MOJO_JANSEN_RIT = _KERNEL.available


def simulate_jansen_rit(
    y0_init: float,
    y3_init: float,
    y1_init: float,
    y4_init: float,
    y2_init: float,
    y5_init: float,
    a_exc: float,
    b_exc: float,
    a_rate: float,
    b_rate: float,
    c: float,
    e0: float,
    v0: float,
    r: float,
    dt: float,
    p_ext: npt.ArrayLike,
) -> JansenRitResult:
    """Run the Mojo implementation of the equation-(6) recurrence."""
    drive = finite_vector(p_ext, "p_ext")
    kernel = _KERNEL.require()
    traces = [np.empty(drive.size, dtype=np.float64) for _ in range(7)]
    finals: list[npt.NDArray[np.float64]] = [np.empty(1, dtype=np.float64) for _ in range(6)]
    status = kernel(
        drive.size,
        *(
            float(value)
            for value in (
                y0_init,
                y3_init,
                y1_init,
                y4_init,
                y2_init,
                y5_init,
                a_exc,
                b_exc,
                a_rate,
                b_rate,
                c,
                e0,
                v0,
                r,
                dt,
            )
        ),
        drive.ctypes.data,
        *(trace.ctypes.data for trace in traces),
        *(final.ctypes.data for final in finals),
    )
    if status == 4:
        raise FloatingPointError("jansen_rit_simulate_c reached a state out of its range")
    if status != 0:
        raise RuntimeError(f"jansen_rit_simulate_c rejected the contract with code {status}")
    keys = ("y0", "y3", "y1", "y4", "y2", "y5", "eeg")
    result: JansenRitResult = {key: trace for key, trace in zip(keys, traces, strict=True)}
    for key, final in zip(keys[:6], finals, strict=True):
        result[f"{key}_final"] = float(final[0])
    return result


__all__ = ["_HAS_MOJO_JANSEN_RIT", "simulate_jansen_rit"]
