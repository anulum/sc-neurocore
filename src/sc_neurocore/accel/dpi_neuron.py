# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — DPI acceleration backend loading and execution

"""Load and execute the native current-mode DPI neuron backends."""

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

_DPIState = tuple[float, float, float]
_DPIResult = tuple[npt.NDArray[np.float64], int, _DPIState]
_DPICompleteResult = tuple[object, object, object, object, _DPIState]


def _load_engine_dpi() -> tuple[type[Any], Any]:
    """Return the Rust compatibility class and complete batch function."""
    engine = importlib.import_module("sc_neurocore_engine")
    return cast(type[Any], engine.DPINeuron), engine.dpi_neuron_simulate_complete


_EngineDPICls: type[Any] | None
_EngineDPICompleteFn: Any | None
try:
    _EngineDPICls, _EngineDPICompleteFn = _load_engine_dpi()
    _HAS_RUST = True
except (ImportError, AttributeError):
    _EngineDPICls = None
    _EngineDPICompleteFn = None
    _HAS_RUST = False

_ACCEL_ROOT = Path(__file__).resolve().parent
_INPUTS = [*[ctypes.c_double] * 18, ctypes.c_int64, ctypes.c_double]
_TRACE_ARGUMENTS = [*_INPUTS, ctypes.c_void_p]
_PACKET_ARGUMENTS = [*_INPUTS, *[ctypes.c_void_p] * 4]


class _Kernels(NamedTuple):
    """The C functions of one library: a current trace, and one with the state of each step."""

    trace: Callable[..., int]
    packet: Callable[..., int]


def _open_go() -> _Kernels:
    """Open both C functions of the Go library."""
    library = _ACCEL_ROOT / "go" / "neurons" / "dpi_neuron" / "libdpi_neuron.so"
    build = "go build -buildmode=c-shared -o libdpi_neuron.so ."
    return _Kernels(
        open_native_kernel(
            library, "dpi_neuron_simulate_c", _TRACE_ARGUMENTS, build=build
        ).require(),
        open_native_kernel(
            library, "dpi_neuron_simulate_complete_c", _PACKET_ARGUMENTS, build=build
        ).require(),
    )


def _open_mojo() -> _Kernels:
    """Open both C functions of the Mojo library."""
    library = _ACCEL_ROOT / "mojo" / "kernels" / "libdpi_neuron.so"
    build = (
        f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
        "-o libdpi_neuron.so dpi_neuron.mojo"
    )
    return _Kernels(
        open_native_kernel(
            library, "dpi_neuron_simulate_c", _TRACE_ARGUMENTS, build=build, load=load_mojo_library
        ).require(),
        open_native_kernel(
            library,
            "dpi_neuron_simulate_complete_c",
            _PACKET_ARGUMENTS,
            build=build,
            load=load_mojo_library,
        ).require(),
    )


_JULIA = OptionalLane(
    "Julia DPI module",
    JuliaKernel(_ACCEL_ROOT / "julia" / "neurons" / "dpi_neuron.jl", "DpiNeuronAccel").require,
)
_GO = OptionalLane("Go DPI library", _open_go)
_MOJO = OptionalLane("Mojo DPI library", _open_mojo)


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


def simulate_rust(n_steps: int, current: float) -> _DPIResult:
    """Run the factory-default Rust engine recurrence."""
    engine_class = _EngineDPICls
    if engine_class is None:
        raise RuntimeError("Rust DPI engine is unavailable.")
    neuron = engine_class()
    trace = np.empty(n_steps, dtype=np.float64)
    spikes = 0
    for index in range(n_steps):
        spikes += int(neuron.step(float(current)))
        trace[index] = float(neuron.get_state()["i_mem"])
    state = neuron.get_state()
    return (
        trace,
        spikes,
        (
            float(state["i_mem"]),
            float(state["i_ahp"]),
            float(state["refractory_time"]),
        ),
    )


def simulate_rust_complete(
    i_mem: float,
    i_ahp: float,
    refractory_time: float,
    i_threshold: float,
    i_reset: float,
    i_rest: float,
    i_tau: float,
    i_g: float,
    i_tau_ahp: float,
    i_ga: float,
    i_spike: float,
    i_0: float,
    kappa: float,
    alpha: float,
    tau: float,
    tau_ahp: float,
    refractory_period: float,
    dt: float,
    n_steps: int,
    current: float,
) -> _DPICompleteResult:
    """Run the complete configurable production Rust batch."""
    if _EngineDPICompleteFn is None:
        raise RuntimeError("Rust DPI complete batch is unavailable.")
    result = _EngineDPICompleteFn(
        i_mem,
        i_ahp,
        refractory_time,
        i_threshold,
        i_reset,
        i_rest,
        i_tau,
        i_g,
        i_tau_ahp,
        i_ga,
        i_spike,
        i_0,
        kappa,
        alpha,
        tau,
        tau_ahp,
        refractory_period,
        dt,
        n_steps,
        current,
    )
    raw_events = result[3]
    events: object
    if isinstance(raw_events, (bytes, bytearray, memoryview)):
        events = np.frombuffer(raw_events, dtype=np.uint8).copy()
    else:
        events = raw_events
    return (
        result[0],
        result[1],
        result[2],
        events,
        (
            float(result[4]),
            float(result[5]),
            float(result[6]),
        ),
    )


def simulate_julia(
    i_mem: float,
    i_ahp: float,
    refractory_time: float,
    i_threshold: float,
    i_reset: float,
    i_rest: float,
    i_tau: float,
    i_g: float,
    i_tau_ahp: float,
    i_ga: float,
    i_spike: float,
    i_0: float,
    kappa: float,
    alpha: float,
    tau: float,
    tau_ahp: float,
    refractory_period: float,
    dt: float,
    n_steps: int,
    current: float,
) -> _DPIResult:
    """Run the Julia recurrence with the complete circuit contract."""
    result = _JULIA.require().simulate_trace(
        i_mem,
        i_ahp,
        refractory_time,
        i_threshold,
        i_reset,
        i_rest,
        i_tau,
        i_g,
        i_tau_ahp,
        i_ga,
        i_spike,
        i_0,
        kappa,
        alpha,
        tau,
        tau_ahp,
        refractory_period,
        dt,
        n_steps,
        current,
    )
    trace = np.ascontiguousarray(np.asarray(result.trace, dtype=np.float64))
    state = (float(result.i_mem_f), float(result.i_ahp_f), float(result.refractory_time_f))
    return trace, int(result.spikes), state


def simulate_julia_complete(
    i_mem: float,
    i_ahp: float,
    refractory_time: float,
    i_threshold: float,
    i_reset: float,
    i_rest: float,
    i_tau: float,
    i_g: float,
    i_tau_ahp: float,
    i_ga: float,
    i_spike: float,
    i_0: float,
    kappa: float,
    alpha: float,
    tau: float,
    tau_ahp: float,
    refractory_period: float,
    dt: float,
    n_steps: int,
    current: float,
) -> _DPICompleteResult:
    """Run the complete configurable Julia batch."""
    result = _JULIA.require().simulate_complete(
        i_mem,
        i_ahp,
        refractory_time,
        i_threshold,
        i_reset,
        i_rest,
        i_tau,
        i_g,
        i_tau_ahp,
        i_ga,
        i_spike,
        i_0,
        kappa,
        alpha,
        tau,
        tau_ahp,
        refractory_period,
        dt,
        n_steps,
        current,
    )
    return (
        result.i_mem,
        result.i_ahp,
        result.refractory,
        result.events,
        (
            float(result.i_mem_f),
            float(result.i_ahp_f),
            float(result.refractory_time_f),
        ),
    )


def _simulate_c(
    kernel: Callable[..., int],
    lane: str,
    values: tuple[float, ...],
    n_steps: int,
    current: float,
) -> _DPIResult:
    """Run the C function of one library that writes the final state behind the trace."""
    output = np.empty(n_steps + 3, dtype=np.float64)
    spikes = kernel(*values, n_steps, current, output.ctypes.data)
    if spikes < 0:
        raise FloatingPointError(f"{lane} DPI kernel rejected the simulation contract.")
    i_mem, i_ahp, refractory_time = output[n_steps:].tolist()
    return np.ascontiguousarray(output[:n_steps]), spikes, (i_mem, i_ahp, refractory_time)


def _simulate_c_complete(
    kernel: Callable[..., int],
    lane: str,
    values: tuple[float, ...],
    n_steps: int,
    current: float,
) -> _DPICompleteResult:
    """Run the C function of one library that writes the state and the event of each step."""
    i_mem = np.empty(n_steps + 1, dtype=np.float64)
    i_ahp = np.empty(n_steps + 1, dtype=np.float64)
    refractory = np.empty(n_steps + 1, dtype=np.float64)
    events = np.empty(n_steps, dtype=np.uint8)
    count = kernel(
        *values,
        n_steps,
        current,
        i_mem.ctypes.data,
        i_ahp.ctypes.data,
        refractory.ctypes.data,
        events.ctypes.data,
    )
    if count < 0 or count != int(np.sum(events, dtype=np.int64)):
        raise FloatingPointError(f"{lane} DPI complete kernel rejected its packet.")
    state = (float(i_mem[n_steps]), float(i_ahp[n_steps]), float(refractory[n_steps]))
    return (
        np.ascontiguousarray(i_mem[:n_steps]),
        np.ascontiguousarray(i_ahp[:n_steps]),
        np.ascontiguousarray(refractory[:n_steps]),
        np.ascontiguousarray(events),
        state,
    )


def simulate_go(
    i_mem: float,
    i_ahp: float,
    refractory_time: float,
    i_threshold: float,
    i_reset: float,
    i_rest: float,
    i_tau: float,
    i_g: float,
    i_tau_ahp: float,
    i_ga: float,
    i_spike: float,
    i_0: float,
    kappa: float,
    alpha: float,
    tau: float,
    tau_ahp: float,
    refractory_period: float,
    dt: float,
    n_steps: int,
    current: float,
) -> _DPIResult:
    """Run the Go recurrence through its C ABI."""
    kernel = _GO.require().trace
    values = (
        i_mem,
        i_ahp,
        refractory_time,
        i_threshold,
        i_reset,
        i_rest,
        i_tau,
        i_g,
        i_tau_ahp,
        i_ga,
        i_spike,
        i_0,
        kappa,
        alpha,
        tau,
        tau_ahp,
        refractory_period,
        dt,
    )
    return _simulate_c(kernel, "Go", values, n_steps, current)


def simulate_mojo(
    i_mem: float,
    i_ahp: float,
    refractory_time: float,
    i_threshold: float,
    i_reset: float,
    i_rest: float,
    i_tau: float,
    i_g: float,
    i_tau_ahp: float,
    i_ga: float,
    i_spike: float,
    i_0: float,
    kappa: float,
    alpha: float,
    tau: float,
    tau_ahp: float,
    refractory_period: float,
    dt: float,
    n_steps: int,
    current: float,
) -> _DPIResult:
    """Run the Mojo recurrence through its C ABI."""
    kernel = _MOJO.require().trace
    values = (
        i_mem,
        i_ahp,
        refractory_time,
        i_threshold,
        i_reset,
        i_rest,
        i_tau,
        i_g,
        i_tau_ahp,
        i_ga,
        i_spike,
        i_0,
        kappa,
        alpha,
        tau,
        tau_ahp,
        refractory_period,
        dt,
    )
    return _simulate_c(kernel, "Mojo", values, n_steps, current)


def simulate_go_complete(
    i_mem: float,
    i_ahp: float,
    refractory_time: float,
    i_threshold: float,
    i_reset: float,
    i_rest: float,
    i_tau: float,
    i_g: float,
    i_tau_ahp: float,
    i_ga: float,
    i_spike: float,
    i_0: float,
    kappa: float,
    alpha: float,
    tau: float,
    tau_ahp: float,
    refractory_period: float,
    dt: float,
    n_steps: int,
    current: float,
) -> _DPICompleteResult:
    """Run the complete configurable Go batch through its C ABI."""
    kernel = _GO.require().packet
    values = (
        i_mem,
        i_ahp,
        refractory_time,
        i_threshold,
        i_reset,
        i_rest,
        i_tau,
        i_g,
        i_tau_ahp,
        i_ga,
        i_spike,
        i_0,
        kappa,
        alpha,
        tau,
        tau_ahp,
        refractory_period,
        dt,
    )
    return _simulate_c_complete(kernel, "Go", values, n_steps, current)


def simulate_mojo_complete(
    i_mem: float,
    i_ahp: float,
    refractory_time: float,
    i_threshold: float,
    i_reset: float,
    i_rest: float,
    i_tau: float,
    i_g: float,
    i_tau_ahp: float,
    i_ga: float,
    i_spike: float,
    i_0: float,
    kappa: float,
    alpha: float,
    tau: float,
    tau_ahp: float,
    refractory_period: float,
    dt: float,
    n_steps: int,
    current: float,
) -> _DPICompleteResult:
    """Run the complete configurable Mojo batch through its C ABI."""
    kernel = _MOJO.require().packet
    values = (
        i_mem,
        i_ahp,
        refractory_time,
        i_threshold,
        i_reset,
        i_rest,
        i_tau,
        i_g,
        i_tau_ahp,
        i_ga,
        i_spike,
        i_0,
        kappa,
        alpha,
        tau,
        tau_ahp,
        refractory_period,
        dt,
    )
    return _simulate_c_complete(kernel, "Mojo", values, n_steps, current)
