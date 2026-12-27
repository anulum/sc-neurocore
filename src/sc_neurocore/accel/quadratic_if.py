# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Quadratic IF acceleration backend loading and execution

"""Load and execute the native Quadratic IF acceleration backends."""

from __future__ import annotations

import ctypes
import importlib
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple, cast

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.mojo.isa_baseline import MOJO_TARGET_CPU
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.native_kernel import open_native_kernel
from sc_neurocore.accel.optional_lane import OptionalLane


def _load_engine_quadratic_if() -> tuple[type[Any], Any]:
    """Return the Rust compatibility class and checked complete batch."""
    engine = importlib.import_module("sc_neurocore_engine")
    return cast(type[Any], engine.QuadraticIFNeuron), engine.quadratic_if_simulate_complete


_EngineQuadraticIFCls: type[Any] | None
_EngineQuadraticIFCompleteFn: Any | None
try:
    _EngineQuadraticIFCls, _EngineQuadraticIFCompleteFn = _load_engine_quadratic_if()
    _HAS_RUST = True
except (ImportError, AttributeError):
    _EngineQuadraticIFCls = None
    _EngineQuadraticIFCompleteFn = None
    _HAS_RUST = False

_ACCEL_ROOT = Path(__file__).resolve().parent
_TRACE_ARGUMENTS = [
    *[ctypes.c_double] * 4,
    ctypes.c_int64,
    ctypes.c_double,
    ctypes.c_void_p,
]
_PACKET_ARGUMENTS = [
    *[ctypes.c_double] * 4,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_double,
    ctypes.c_void_p,
    ctypes.c_void_p,
]


class _Kernels(NamedTuple):
    """The C functions of one library: a voltage trace, and one with the event of each step."""

    trace: Callable[..., int]
    packet: Callable[..., int]


def _open_go() -> _Kernels:
    """Open both C functions of the Go library."""
    library = _ACCEL_ROOT / "go" / "neurons" / "quadratic_if" / "libquadratic_if.so"
    build = "go build -buildmode=c-shared -o libquadratic_if.so ."
    return _Kernels(
        open_native_kernel(
            library, "quadratic_if_simulate_c", _TRACE_ARGUMENTS, build=build
        ).require(),
        open_native_kernel(
            library, "quadratic_if_simulate_complete_c", _PACKET_ARGUMENTS, build=build
        ).require(),
    )


def _open_mojo() -> _Kernels:
    """Open both C functions of the Mojo library."""
    library = _ACCEL_ROOT / "mojo" / "kernels" / "libquadratic_if.so"
    build = (
        f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
        "-o libquadratic_if.so quadratic_if.mojo"
    )
    return _Kernels(
        open_native_kernel(
            library,
            "quadratic_if_simulate_c",
            _TRACE_ARGUMENTS,
            build=build,
            load=load_mojo_library,
        ).require(),
        open_native_kernel(
            library,
            "quadratic_if_simulate_complete_c",
            _PACKET_ARGUMENTS,
            build=build,
            load=load_mojo_library,
        ).require(),
    )


_JULIA = OptionalLane(
    "Julia Quadratic IF module",
    JuliaKernel(_ACCEL_ROOT / "julia" / "neurons" / "quadratic_if.jl", "QuadraticIfAccel").require,
)
_GO = OptionalLane("Go Quadratic IF library", _open_go)
_MOJO = OptionalLane("Mojo Quadratic IF library", _open_mojo)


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


def simulate_rust(n_steps: int, current: float) -> tuple[npt.NDArray[np.float64], int, float]:
    """Run the factory-default Rust engine exact-flow recurrence."""
    engine_class = _EngineQuadraticIFCls
    if engine_class is None:
        raise RuntimeError("Rust Quadratic IF engine is unavailable.")
    neuron = engine_class()
    trace = np.empty(n_steps, dtype=np.float64)
    spikes = 0
    for index in range(n_steps):
        spikes += int(neuron.step(float(current)))
        trace[index] = float(neuron.get_state()["v"])
    return trace, spikes, float(neuron.get_state()["v"])


def simulate_julia(
    v: float,
    v_reset: float,
    v_peak: float,
    dt: float,
    n_steps: int,
    current: float,
) -> tuple[npt.NDArray[np.float64], int, float]:
    """Run the Julia recurrence with the complete numeric contract."""
    result = _JULIA.require().simulate_trace(
        float(v),
        float(v_reset),
        float(v_peak),
        float(dt),
        int(n_steps),
        float(current),
    )
    trace = np.ascontiguousarray(np.asarray(result.trace, dtype=np.float64))
    return trace, int(result.spikes), float(result.vf)


def _trace(
    kernel: Callable[..., int],
    lane: str,
    v: float,
    v_reset: float,
    v_peak: float,
    dt: float,
    n_steps: int,
    current: float,
) -> tuple[npt.NDArray[np.float64], int, float]:
    """Run the C function of one library that returns the voltage trace."""
    output = np.empty(n_steps + 1, dtype=np.float64)
    spikes = kernel(v, v_reset, v_peak, dt, n_steps, current, output.ctypes.data)
    if spikes < 0:
        raise FloatingPointError(f"{lane} Quadratic IF kernel rejected the simulation contract.")
    return np.ascontiguousarray(output[:n_steps]), spikes, float(output[n_steps])


def simulate_go(
    v: float,
    v_reset: float,
    v_peak: float,
    dt: float,
    n_steps: int,
    current: float,
) -> tuple[npt.NDArray[np.float64], int, float]:
    """Run the Go recurrence through its C ABI."""
    return _trace(_GO.require().trace, "Go", v, v_reset, v_peak, dt, n_steps, current)


def simulate_mojo(
    v: float,
    v_reset: float,
    v_peak: float,
    dt: float,
    n_steps: int,
    current: float,
) -> tuple[npt.NDArray[np.float64], int, float]:
    """Run the Mojo recurrence through its C ABI."""
    return _trace(_MOJO.require().trace, "Mojo", v, v_reset, v_peak, dt, n_steps, current)


def simulate_rust_complete(
    v: float,
    v_reset: float,
    v_peak: float,
    dt: float,
    source_profile: bool,
    n_steps: int,
    current: float,
) -> tuple[object, object, float]:
    """Run the checked profile-explicit production Rust batch."""
    if _EngineQuadraticIFCompleteFn is None:
        raise RuntimeError("Rust Quadratic IF complete batch is unavailable.")
    result = _EngineQuadraticIFCompleteFn(v, v_reset, v_peak, dt, source_profile, n_steps, current)
    return result[0], result[1], float(result[2])


def simulate_julia_complete(
    v: float,
    v_reset: float,
    v_peak: float,
    dt: float,
    source_profile: bool,
    n_steps: int,
    current: float,
) -> tuple[object, object, float]:
    """Run the checked profile-explicit Julia batch."""
    result = _JULIA.require().simulate_complete(
        v, v_reset, v_peak, dt, source_profile, n_steps, current
    )
    return result.trace, result.events, float(result.vf)


def _packet(
    kernel: Callable[..., int],
    lane: str,
    v: float,
    v_reset: float,
    v_peak: float,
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
        v_reset,
        v_peak,
        dt,
        int(source_profile),
        n_steps,
        current,
        voltage.ctypes.data,
        events.ctypes.data,
    )
    if count < 0 or count != int(np.sum(events, dtype=np.int64)):
        raise FloatingPointError(f"{lane} Quadratic IF kernel rejected its packet.")
    return np.ascontiguousarray(voltage[:n_steps]), events, float(voltage[n_steps])


def simulate_go_complete(
    v: float,
    v_reset: float,
    v_peak: float,
    dt: float,
    source_profile: bool,
    n_steps: int,
    current: float,
) -> tuple[object, object, float]:
    """Run the failure-atomic Go complete C-ABI packet."""
    return _packet(
        _GO.require().packet, "Go", v, v_reset, v_peak, dt, source_profile, n_steps, current
    )


def simulate_mojo_complete(
    v: float,
    v_reset: float,
    v_peak: float,
    dt: float,
    source_profile: bool,
    n_steps: int,
    current: float,
) -> tuple[object, object, float]:
    """Run the failure-atomic Mojo complete C-ABI packet."""
    return _packet(
        _MOJO.require().packet, "Mojo", v, v_reset, v_peak, dt, source_profile, n_steps, current
    )
