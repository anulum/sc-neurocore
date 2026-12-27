# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo-backed Wilson-Cowan simulator (ctypes dispatch)

r"""Python entry point for the Mojo-compiled Wilson-Cowan N-step simulator.

Build:

    cd src/sc_neurocore/accel/mojo/wilson_cowan
    mojo build --emit shared-lib --target-cpu x86-64-v3 \\
        -o libwilson_cowan.so wilson_cowan.mojo

The `.so` is platform-specific and gitignored; the `.mojo` source is
tracked.

The Wilson-Cowan transfer function uses the same branch-stable logistic as the
Python reference, so its exponential is evaluated only at non-positive
arguments even at finite saturation inputs.
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.finite_vector import C_INT_MAX, finite_vector
from sc_neurocore.accel.mojo.isa_baseline import MOJO_TARGET_CPU
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.native_kernel import open_native_kernel

_KERNEL = open_native_kernel(
    Path(__file__).resolve().parent / "libwilson_cowan.so",
    "wilson_cowan_simulate_c",
    [
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ],
    build=(
        f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
        "-o libwilson_cowan.so wilson_cowan.mojo"
    ),
    load=load_mojo_library,
)
_HAS_MOJO_WILSON_COWAN = _KERNEL.available


def _validate_configuration(
    e: float,
    i: float,
    w_ee: float,
    w_ei: float,
    w_ie: float,
    w_ii: float,
    tau_e: float,
    tau_i: float,
    a: float,
    theta: float,
    dt: float,
) -> None:
    """Reject unsafe scalars before crossing the exported Mojo boundary."""
    values = (e, i, w_ee, w_ei, w_ie, w_ii, tau_e, tau_i, a, theta, dt)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Wilson-Cowan configuration must be finite")
    if any(weight < 0.0 for weight in (w_ee, w_ei, w_ie, w_ii)):
        raise ValueError("Wilson-Cowan weights must be non-negative")
    if tau_e <= 0.0 or tau_i <= 0.0 or a <= 0.0 or dt <= 0.0:
        raise ValueError("Wilson-Cowan time constants, gain, and dt must be positive")
    z = -a * theta
    exp_z = math.exp(z) if z < 0.0 else math.exp(-z)
    baseline = exp_z / (1.0 + exp_z) if z < 0.0 else 1.0 / (1.0 + exp_z)
    if not -baseline <= e <= 1.0 or not -baseline <= i <= 1.0:
        raise ValueError("Wilson-Cowan initial rates are outside the state envelope")


def simulate_wilson_cowan(
    e_init: float,
    i_init: float,
    w_ee: float,
    w_ei: float,
    w_ie: float,
    w_ii: float,
    tau_e: float,
    tau_i: float,
    a: float,
    theta: float,
    dt: float,
    ext_input: npt.ArrayLike,
) -> dict[str, npt.NDArray[np.float64] | float]:
    """Run the Mojo-accelerated Wilson-Cowan N-step simulator.

    The external drive must be a one-dimensional time-series. The wrapper
    validates that shape before crossing the ctypes boundary so the Mojo shared
    library never receives an implicitly flattened matrix.
    """
    ext = finite_vector(ext_input, "ext_input", C_INT_MAX)
    _validate_configuration(
        e_init,
        i_init,
        w_ee,
        w_ei,
        w_ie,
        w_ii,
        tau_e,
        tau_i,
        a,
        theta,
        dt,
    )
    kernel = _KERNEL.require()
    n = ext.size
    e_out = np.empty(n, dtype=np.float64)
    i_out = np.empty(n, dtype=np.float64)
    e_final = np.zeros(1, dtype=np.float64)
    i_final = np.zeros(1, dtype=np.float64)
    rc = kernel(
        n,
        ctypes.c_double(e_init),
        ctypes.c_double(i_init),
        ctypes.c_double(w_ee),
        ctypes.c_double(w_ei),
        ctypes.c_double(w_ie),
        ctypes.c_double(w_ii),
        ctypes.c_double(tau_e),
        ctypes.c_double(tau_i),
        ctypes.c_double(a),
        ctypes.c_double(theta),
        ctypes.c_double(dt),
        ext.ctypes.data,
        e_out.ctypes.data,
        i_out.ctypes.data,
        e_final.ctypes.data,
        i_final.ctypes.data,
    )
    if rc != 0:  # every argument passed the same checks above
        raise FloatingPointError("Mojo wilson_cowan_simulate_c reached a state out of its range")
    return {
        "e": e_out,
        "i": i_out,
        "e_final": float(e_final[0]),
        "i_final": float(i_final[0]),
    }
