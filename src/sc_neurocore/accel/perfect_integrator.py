# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Perfect-integrator acceleration backend execution

"""Load and execute profile-explicit native perfect-integrator backends."""

from __future__ import annotations

import ctypes
import importlib
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np

from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.mojo.isa_baseline import MOJO_TARGET_CPU
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.native_kernel import open_native_kernel
from sc_neurocore.accel.optional_lane import OptionalLane


def _load_engine_perfect_integrator() -> tuple[type[Any], Any]:
    """Return the Rust compatibility class and complete-batch entrypoint."""
    engine = importlib.import_module("sc_neurocore_engine")
    return (
        cast(type[Any], engine.PerfectIntegratorNeuron),
        engine.perfect_integrator_simulate_complete,
    )


_EnginePerfectIntegratorCls: type[Any] | None
_EnginePerfectIntegratorCompleteFn: Any | None
try:
    (
        _EnginePerfectIntegratorCls,
        _EnginePerfectIntegratorCompleteFn,
    ) = _load_engine_perfect_integrator()
    _HAS_RUST = True
except (ImportError, AttributeError):
    _EnginePerfectIntegratorCls = None
    _EnginePerfectIntegratorCompleteFn = None
    _HAS_RUST = False

_ACCEL_ROOT = Path(__file__).resolve().parent
_C_ARGUMENTS = [
    *[ctypes.c_double] * 5,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_double,
    ctypes.c_void_p,
    ctypes.c_void_p,
]


def _open_go() -> Callable[..., int]:
    """Open the C function of the Go library."""
    return open_native_kernel(
        _ACCEL_ROOT / "go" / "neurons" / "perfect_integrator" / "libperfect_integrator.so",
        "perfect_integrator_simulate_complete_c",
        _C_ARGUMENTS,
        build="go build -buildmode=c-shared -o libperfect_integrator.so .",
    ).require()


def _open_mojo() -> Callable[..., int]:
    """Open the C function of the Mojo library."""
    return open_native_kernel(
        _ACCEL_ROOT / "mojo" / "kernels" / "libperfect_integrator.so",
        "perfect_integrator_simulate_complete_c",
        _C_ARGUMENTS,
        build=(
            f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
            "-o libperfect_integrator.so perfect_integrator.mojo"
        ),
        load=load_mojo_library,
    ).require()


_JULIA = OptionalLane(
    "Julia PerfectIntegrator module",
    JuliaKernel(
        _ACCEL_ROOT / "julia" / "neurons" / "perfect_integrator.jl", "PerfectIntegratorAccel"
    ).require,
)
_GO = OptionalLane("Go PerfectIntegrator library", _open_go)
_MOJO = OptionalLane("Mojo PerfectIntegrator library", _open_mojo)


def ensure_julia_loaded() -> bool:
    """Start Julia and load the committed module unless that is done.

    Returns
    -------
    bool
        Whether the module can be called. It cannot where ``juliacall`` is not installed, where
        Julia does not start or does not take the source, and where the source is missing.
    """
    return _JULIA.load()


def ensure_go_loaded() -> bool:
    """Load the Go library unless that is done.

    Returns
    -------
    bool
        Whether the library can be called. It cannot when it is not built, is damaged or was built
        from other sources.
    """
    return _GO.load()


def ensure_mojo_loaded() -> bool:
    """Load the Mojo library unless that is done.

    Returns
    -------
    bool
        Whether the library can be called. It cannot when it is not built, is damaged, was built
        from other sources or needs a newer processor.
    """
    return _MOJO.load()


def simulate_rust_complete(
    v: float,
    c_m: float,
    v_threshold: float,
    v_reset: float,
    dt: float,
    source_profile: bool,
    n_steps: int,
    current: float,
) -> tuple[object, object, float]:
    """Run the complete profile-explicit Rust production batch."""
    if _EnginePerfectIntegratorCompleteFn is None:
        raise RuntimeError("Rust PerfectIntegrator complete batch is unavailable.")
    result = _EnginePerfectIntegratorCompleteFn(
        v, c_m, v_threshold, v_reset, dt, source_profile, n_steps, current
    )
    return result[0], result[1], float(result[2])


def simulate_julia_complete(
    v: float,
    c_m: float,
    v_threshold: float,
    v_reset: float,
    dt: float,
    source_profile: bool,
    n_steps: int,
    current: float,
) -> tuple[object, object, float]:
    """Run the complete profile-explicit Julia batch."""
    result = _JULIA.require().simulate_complete(
        v, c_m, v_threshold, v_reset, dt, source_profile, n_steps, current
    )
    return result.trace, result.events, float(result.vf)


def _packet(
    kernel: Callable[..., int],
    lane: str,
    v: float,
    c_m: float,
    v_threshold: float,
    v_reset: float,
    dt: float,
    source_profile: bool,
    n_steps: int,
    current: float,
) -> tuple[object, object, float]:
    """Run the C function of one library that returns the voltage trace and the events."""
    voltage = np.empty(n_steps + 1, dtype=np.float64)
    events = np.empty(n_steps, dtype=np.uint8)
    count = kernel(
        v,
        c_m,
        v_threshold,
        v_reset,
        dt,
        int(source_profile),
        n_steps,
        current,
        voltage.ctypes.data,
        events.ctypes.data,
    )
    if count < 0 or count != int(np.sum(events, dtype=np.int64)):
        raise FloatingPointError(f"{lane} PerfectIntegrator kernel rejected its packet.")
    return np.ascontiguousarray(voltage[:n_steps]), events, float(voltage[n_steps])


def simulate_go_complete(
    v: float,
    c_m: float,
    v_threshold: float,
    v_reset: float,
    dt: float,
    source_profile: bool,
    n_steps: int,
    current: float,
) -> tuple[object, object, float]:
    """Run the complete Go batch through its mutation-free C ABI."""
    kernel = _GO.require()
    return _packet(kernel, "Go", v, c_m, v_threshold, v_reset, dt, source_profile, n_steps, current)


def simulate_mojo_complete(
    v: float,
    c_m: float,
    v_threshold: float,
    v_reset: float,
    dt: float,
    source_profile: bool,
    n_steps: int,
    current: float,
) -> tuple[object, object, float]:
    """Run the complete Mojo batch through its mutation-free C ABI."""
    kernel = _MOJO.require()
    return _packet(
        kernel, "Mojo", v, c_m, v_threshold, v_reset, dt, source_profile, n_steps, current
    )
