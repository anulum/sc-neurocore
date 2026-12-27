# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Lapicque acceleration backend loading and execution

"""Load and execute the native Lapicque acceleration backends."""

from __future__ import annotations

import ctypes
import importlib
import sys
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


def _load_engine_lapicque() -> tuple[type[Any], Any]:
    """Return the Rust compatibility class and complete-batch entrypoint."""
    engine = importlib.import_module("sc_neurocore_engine")
    return cast(type[Any], engine.LapicqueNeuron), engine.lapicque_simulate_complete


_EngineLapicqueCls: type[Any] | None
_EngineLapicqueCompleteFn: Any | None
try:
    _EngineLapicqueCls, _EngineLapicqueCompleteFn = _load_engine_lapicque()
    _HAS_RUST = True
except (ImportError, AttributeError):
    _EngineLapicqueCls = None
    _EngineLapicqueCompleteFn = None
    _HAS_RUST = False

_ACCEL_ROOT = Path(__file__).resolve().parent
_TRACE_ARGUMENTS = [*[ctypes.c_double] * 7, ctypes.c_int64, ctypes.c_double, ctypes.c_void_p]
_PACKET_ARGUMENTS = [
    *[ctypes.c_double] * 10,
    *[ctypes.c_int64] * 3,
    ctypes.c_double,
    ctypes.c_void_p,
    ctypes.c_void_p,
]


class _Kernels(NamedTuple):
    """The C functions of one library: a voltage trace, and one with the event of each step."""

    trace: Callable[..., int]
    packet: Callable[..., int]
    library: Path


def _open_go() -> _Kernels:
    """Open both C functions of the Go library."""
    library = _ACCEL_ROOT / "go" / "neurons" / "lapicque" / "liblapicque.so"
    build = "go build -buildmode=c-shared -o liblapicque.so ."
    return _Kernels(
        open_native_kernel(library, "lapicque_simulate_c", _TRACE_ARGUMENTS, build=build).require(),
        open_native_kernel(
            library, "lapicque_simulate_complete_c", _PACKET_ARGUMENTS, build=build
        ).require(),
        library,
    )


def _open_mojo() -> _Kernels:
    """Open both C functions of the Mojo library."""
    library = _ACCEL_ROOT / "mojo" / "kernels" / "liblapicque.so"
    build = (
        f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
        "-o liblapicque.so lapicque.mojo"
    )
    return _Kernels(
        open_native_kernel(
            library, "lapicque_simulate_c", _TRACE_ARGUMENTS, build=build, load=load_mojo_library
        ).require(),
        open_native_kernel(
            library,
            "lapicque_simulate_complete_c",
            _PACKET_ARGUMENTS,
            build=build,
            load=load_mojo_library,
        ).require(),
        library,
    )


_JULIA = OptionalLane(
    "Julia Lapicque module",
    JuliaKernel(_ACCEL_ROOT / "julia" / "neurons" / "lapicque.jl", "LapicqueAccel").require,
)
_GO = OptionalLane("Go Lapicque library", _open_go)
_MOJO = OptionalLane("Mojo Lapicque library", _open_mojo)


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


def backend_available(backend: str) -> bool:
    """Return whether one named Lapicque lane can run here.

    It asks the same loaders the model's dispatch asks, so the test gate that
    consults it (``tests.native_lane_requirement``) cannot disagree with the
    dispatch.
    """
    if backend == "python":
        return True
    if backend == "rust":
        return _HAS_RUST
    if backend == "julia":
        return ensure_julia_loaded()
    if backend == "go":
        return ensure_go_loaded()
    if backend == "mojo":
        return ensure_mojo_loaded()
    return False


def lane_libraries(lane: str) -> tuple[Path, ...]:
    """Return the native library files a loaded lane runs, for the lane record of a run.

    Parameters
    ----------
    lane : str
        A Lapicque lane.

    Returns
    -------
    tuple[Path, ...]
        For ``rust``, the native module that provides the engine's entry point;
        for ``go`` and ``mojo``, the shared library the loader opened. Empty for
        ``python`` and ``julia``, which load no native library of their own, and
        for a lane that is not loaded.
    """
    if lane == "rust":
        module = sys.modules.get(getattr(_EngineLapicqueCompleteFn, "__module__", None) or "")
        origin = getattr(module, "__file__", None)
        return (Path(origin),) if isinstance(origin, str) else ()
    kernels = {"go": _GO, "mojo": _MOJO}[lane].opened if lane in ("go", "mojo") else None
    return () if kernels is None else (kernels.library,)


def simulate_rust(n_steps: int, current: float) -> tuple[npt.NDArray[np.float64], int, float]:
    """Run the factory-default Rust engine recurrence."""
    if _EngineLapicqueCls is None:
        raise RuntimeError("Rust Lapicque engine is unavailable.")
    neuron = _EngineLapicqueCls()
    trace = np.empty(n_steps, dtype=np.float64)
    spikes = 0
    for index in range(n_steps):
        spikes += int(neuron.step(float(current)))
        trace[index] = float(neuron.get_state()["v"])
    return trace, spikes, float(neuron.get_state()["v"])


def simulate_rust_complete(
    v: float,
    v_rest: float,
    v_reset: float,
    v_threshold: float,
    tau: float,
    resistance: float,
    dt: float,
    capacitance: float,
    series_resistance: float,
    polarization_resistance: float,
    excited: bool,
    source_profile: bool,
    n_steps: int,
    drive: float,
) -> tuple[object, object, float, bool]:
    """Run the complete profile-explicit Rust production batch."""
    if _EngineLapicqueCompleteFn is None:
        raise RuntimeError("Rust Lapicque complete batch is unavailable.")
    result = _EngineLapicqueCompleteFn(
        v,
        v_rest,
        v_reset,
        v_threshold,
        tau,
        resistance,
        dt,
        capacitance,
        series_resistance,
        polarization_resistance,
        excited,
        source_profile,
        n_steps,
        drive,
    )
    return result[0], result[1], float(result[2]), bool(result[3])


def simulate_julia(
    v: float,
    v_rest: float,
    v_reset: float,
    v_threshold: float,
    tau: float,
    resistance: float,
    dt: float,
    n_steps: int,
    current: float,
) -> tuple[npt.NDArray[np.float64], int, float]:
    """Run the Julia recurrence with the complete numeric contract."""
    result = _JULIA.require().simulate_trace(
        float(v),
        float(v_rest),
        float(v_reset),
        float(v_threshold),
        float(tau),
        float(resistance),
        float(dt),
        int(n_steps),
        float(current),
    )
    trace = np.ascontiguousarray(np.asarray(result.trace, dtype=np.float64))
    return trace, int(result.spikes), float(result.vf)


def simulate_julia_complete(
    v: float,
    v_rest: float,
    v_reset: float,
    v_threshold: float,
    tau: float,
    resistance: float,
    dt: float,
    capacitance: float,
    series_resistance: float,
    polarization_resistance: float,
    excited: bool,
    source_profile: bool,
    n_steps: int,
    drive: float,
) -> tuple[object, object, float, bool]:
    """Run the complete profile-explicit Julia batch."""
    result = _JULIA.require().simulate_complete(
        v,
        v_rest,
        v_reset,
        v_threshold,
        tau,
        resistance,
        dt,
        capacitance,
        series_resistance,
        polarization_resistance,
        excited,
        source_profile,
        n_steps,
        drive,
    )
    return result.trace, result.events, float(result.vf), bool(result.excited)


def _trace(
    kernel: Callable[..., int],
    lane: str,
    v: float,
    v_rest: float,
    v_reset: float,
    v_threshold: float,
    tau: float,
    resistance: float,
    dt: float,
    n_steps: int,
    current: float,
) -> tuple[npt.NDArray[np.float64], int, float]:
    """Run the C function of one library that returns the voltage trace."""
    output = np.empty(n_steps + 1, dtype=np.float64)
    spikes = kernel(
        v, v_rest, v_reset, v_threshold, tau, resistance, dt, n_steps, current, output.ctypes.data
    )
    if spikes < 0:
        raise FloatingPointError(f"{lane} Lapicque kernel rejected the simulation contract.")
    return np.ascontiguousarray(output[:n_steps]), spikes, float(output[n_steps])


def _packet(
    kernel: Callable[..., int],
    lane: str,
    v: float,
    v_rest: float,
    v_reset: float,
    v_threshold: float,
    tau: float,
    resistance: float,
    dt: float,
    capacitance: float,
    series_resistance: float,
    polarization_resistance: float,
    excited: bool,
    source_profile: bool,
    n_steps: int,
    drive: float,
) -> tuple[object, object, float, bool]:
    """Run the C function of one library that returns the voltage trace and the events."""
    voltage = np.empty(n_steps + 1, dtype=np.float64)
    events = np.empty(n_steps, dtype=np.uint8)
    event_count = kernel(
        v,
        v_rest,
        v_reset,
        v_threshold,
        tau,
        resistance,
        dt,
        capacitance,
        series_resistance,
        polarization_resistance,
        int(excited),
        int(source_profile),
        n_steps,
        drive,
        voltage.ctypes.data,
        events.ctypes.data,
    )
    if event_count < 0:
        raise FloatingPointError(f"{lane} Lapicque kernel rejected the simulation contract.")
    if event_count != int(np.sum(events, dtype=np.int64)):
        raise FloatingPointError(f"{lane} Lapicque event count disagrees with its event trace.")
    final_excited = bool(excited or (source_profile and event_count > 0))
    return voltage[:n_steps], events, float(voltage[n_steps]), final_excited


def simulate_go(
    v: float,
    v_rest: float,
    v_reset: float,
    v_threshold: float,
    tau: float,
    resistance: float,
    dt: float,
    n_steps: int,
    current: float,
) -> tuple[npt.NDArray[np.float64], int, float]:
    """Run the Go service recurrence through its C ABI."""
    kernel = _GO.require().trace
    return _trace(
        kernel, "Go", v, v_rest, v_reset, v_threshold, tau, resistance, dt, n_steps, current
    )


def simulate_go_complete(
    v: float,
    v_rest: float,
    v_reset: float,
    v_threshold: float,
    tau: float,
    resistance: float,
    dt: float,
    capacitance: float,
    series_resistance: float,
    polarization_resistance: float,
    excited: bool,
    source_profile: bool,
    n_steps: int,
    drive: float,
) -> tuple[object, object, float, bool]:
    """Run the complete Go batch through its mutation-free C ABI."""
    return _packet(
        _GO.require().packet,
        "Go",
        v,
        v_rest,
        v_reset,
        v_threshold,
        tau,
        resistance,
        dt,
        capacitance,
        series_resistance,
        polarization_resistance,
        excited,
        source_profile,
        n_steps,
        drive,
    )


def simulate_mojo(
    v: float,
    v_rest: float,
    v_reset: float,
    v_threshold: float,
    tau: float,
    resistance: float,
    dt: float,
    n_steps: int,
    current: float,
) -> tuple[npt.NDArray[np.float64], int, float]:
    """Run the Mojo recurrence through its C ABI."""
    kernel = _MOJO.require().trace
    return _trace(
        kernel, "Mojo", v, v_rest, v_reset, v_threshold, tau, resistance, dt, n_steps, current
    )


def simulate_mojo_complete(
    v: float,
    v_rest: float,
    v_reset: float,
    v_threshold: float,
    tau: float,
    resistance: float,
    dt: float,
    capacitance: float,
    series_resistance: float,
    polarization_resistance: float,
    excited: bool,
    source_profile: bool,
    n_steps: int,
    drive: float,
) -> tuple[object, object, float, bool]:
    """Run the complete Mojo batch through its mutation-free C ABI."""
    return _packet(
        _MOJO.require().packet,
        "Mojo",
        v,
        v_rest,
        v_reset,
        v_threshold,
        tau,
        resistance,
        dt,
        capacitance,
        series_resistance,
        polarization_resistance,
        excited,
        source_profile,
        n_steps,
        drive,
    )
