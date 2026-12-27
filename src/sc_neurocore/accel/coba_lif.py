# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — COBA LIF acceleration backend loading and execution

"""Load and execute the native Brette et al. COBA LIF backends."""

from __future__ import annotations

import ctypes
import importlib
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.mojo.isa_baseline import MOJO_TARGET_CPU
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.native_kernel import open_native_kernel
from sc_neurocore.accel.optional_lane import OptionalLane

_COBAState = tuple[float, float, float, float]
_COBAResult = tuple[npt.NDArray[np.float64], int, _COBAState]


class _EngineRunner(Protocol):
    """Typed boundary for the configurable Rust/PyO3 batch function."""

    def __call__(
        self,
        v: float,
        g_e: float,
        g_i: float,
        refractory_time: float,
        c_m: float,
        g_l: float,
        e_l: float,
        e_e: float,
        e_i: float,
        tau_e: float,
        tau_i: float,
        v_threshold: float,
        v_reset: float,
        refractory_period: float,
        dt: float,
        n_steps: int,
        current: float,
        delta_ge: float,
        delta_gi: float,
    ) -> tuple[npt.NDArray[np.float64], int, float, float, float, float]: ...


def _load_engine_coba() -> _EngineRunner:
    """Return the Rust engine's configurable COBA LIF batch function."""
    engine = importlib.import_module("sc_neurocore_engine")
    return cast(_EngineRunner, engine.py_coba_lif_simulate)


try:
    _engine_coba_simulate: _EngineRunner | None = _load_engine_coba()
    _HAS_RUST = True
except (ImportError, AttributeError):
    _engine_coba_simulate = None
    _HAS_RUST = False

_ACCEL_ROOT = Path(__file__).resolve().parent
_C_ARGUMENTS = [
    *[ctypes.c_double] * 15,
    ctypes.c_int64,
    *[ctypes.c_double] * 3,
    ctypes.c_void_p,
]


def _open_go() -> Callable[..., int]:
    """Open the C function of the Go library."""
    return open_native_kernel(
        _ACCEL_ROOT / "go" / "neurons" / "coba_lif" / "libcoba_lif.so",
        "coba_lif_simulate_c",
        _C_ARGUMENTS,
        build="go build -buildmode=c-shared -o libcoba_lif.so .",
    ).require()


def _open_mojo() -> Callable[..., int]:
    """Open the C function of the Mojo library."""
    return open_native_kernel(
        _ACCEL_ROOT / "mojo" / "kernels" / "libcoba_lif.so",
        "coba_lif_simulate_c",
        _C_ARGUMENTS,
        build=(
            f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
            "-o libcoba_lif.so coba_lif.mojo"
        ),
        load=load_mojo_library,
    ).require()


_JULIA = OptionalLane(
    "Julia COBA LIF module",
    JuliaKernel(_ACCEL_ROOT / "julia" / "neurons" / "coba_lif.jl", "CobaLifAccel").require,
)
_GO = OptionalLane("Go COBA LIF library", _open_go)
_MOJO = OptionalLane("Mojo COBA LIF library", _open_mojo)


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


def simulate_rust(
    v: float,
    g_e: float,
    g_i: float,
    refractory_time: float,
    c_m: float,
    g_l: float,
    e_l: float,
    e_e: float,
    e_i: float,
    tau_e: float,
    tau_i: float,
    v_threshold: float,
    v_reset: float,
    refractory_period: float,
    dt: float,
    n_steps: int,
    current: float,
    delta_ge: float,
    delta_gi: float,
) -> _COBAResult:
    """Run the complete contract through the production Rust engine."""
    simulate = _engine_coba_simulate
    if simulate is None:
        raise RuntimeError("Rust COBA LIF engine is unavailable.")
    result = simulate(
        v,
        g_e,
        g_i,
        refractory_time,
        c_m,
        g_l,
        e_l,
        e_e,
        e_i,
        tau_e,
        tau_i,
        v_threshold,
        v_reset,
        refractory_period,
        dt,
        n_steps,
        current,
        delta_ge,
        delta_gi,
    )
    trace, spikes, v_f, g_e_f, g_i_f, refractory_f = result
    return (
        np.ascontiguousarray(np.asarray(trace, dtype=np.float64)),
        int(spikes),
        (float(v_f), float(g_e_f), float(g_i_f), float(refractory_f)),
    )


def simulate_julia(
    v: float,
    g_e: float,
    g_i: float,
    refractory_time: float,
    c_m: float,
    g_l: float,
    e_l: float,
    e_e: float,
    e_i: float,
    tau_e: float,
    tau_i: float,
    v_threshold: float,
    v_reset: float,
    refractory_period: float,
    dt: float,
    n_steps: int,
    current: float,
    delta_ge: float,
    delta_gi: float,
) -> _COBAResult:
    """Run the Julia recurrence with the complete public contract."""
    result = _JULIA.require().simulate_trace(
        v,
        g_e,
        g_i,
        refractory_time,
        c_m,
        g_l,
        e_l,
        e_e,
        e_i,
        tau_e,
        tau_i,
        v_threshold,
        v_reset,
        refractory_period,
        dt,
        n_steps,
        current,
        delta_ge,
        delta_gi,
    )
    return (
        np.ascontiguousarray(np.asarray(result.trace, dtype=np.float64)),
        int(result.spikes),
        (
            float(result.v_f),
            float(result.g_e_f),
            float(result.g_i_f),
            float(result.refractory_time_f),
        ),
    )


def _simulate_c(
    kernel: Callable[..., int],
    lane: str,
    values: tuple[float, ...],
    n_steps: int,
    current: float,
    delta_ge: float,
    delta_gi: float,
) -> _COBAResult:
    """Run the C function of one library, which writes the final state behind the trace."""
    output = np.empty(n_steps + 4, dtype=np.float64)
    spikes = kernel(*values, n_steps, current, delta_ge, delta_gi, output.ctypes.data)
    if spikes < 0:
        raise FloatingPointError(f"{lane} COBA LIF kernel rejected the contract.")
    v, g_e, g_i, refractory_time = output[n_steps:].tolist()
    return np.ascontiguousarray(output[:n_steps]), spikes, (v, g_e, g_i, refractory_time)


def simulate_go(
    v: float,
    g_e: float,
    g_i: float,
    refractory_time: float,
    c_m: float,
    g_l: float,
    e_l: float,
    e_e: float,
    e_i: float,
    tau_e: float,
    tau_i: float,
    v_threshold: float,
    v_reset: float,
    refractory_period: float,
    dt: float,
    n_steps: int,
    current: float,
    delta_ge: float,
    delta_gi: float,
) -> _COBAResult:
    """Run the Go recurrence through its C ABI."""
    kernel = _GO.require()
    values = (
        v,
        g_e,
        g_i,
        refractory_time,
        c_m,
        g_l,
        e_l,
        e_e,
        e_i,
        tau_e,
        tau_i,
        v_threshold,
        v_reset,
        refractory_period,
        dt,
    )
    return _simulate_c(kernel, "Go", values, n_steps, current, delta_ge, delta_gi)


def simulate_mojo(
    v: float,
    g_e: float,
    g_i: float,
    refractory_time: float,
    c_m: float,
    g_l: float,
    e_l: float,
    e_e: float,
    e_i: float,
    tau_e: float,
    tau_i: float,
    v_threshold: float,
    v_reset: float,
    refractory_period: float,
    dt: float,
    n_steps: int,
    current: float,
    delta_ge: float,
    delta_gi: float,
) -> _COBAResult:
    """Run the Mojo recurrence through its C ABI."""
    kernel = _MOJO.require()
    values = (
        v,
        g_e,
        g_i,
        refractory_time,
        c_m,
        g_l,
        e_l,
        e_e,
        e_i,
        tau_e,
        tau_i,
        v_threshold,
        v_reset,
        refractory_period,
        dt,
    )
    return _simulate_c(kernel, "Mojo", values, n_steps, current, delta_ge, delta_gi)
