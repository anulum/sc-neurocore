# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — McCulloch-Pitts acceleration loading and result validation

"""Load exact Rust, Julia, Go and Mojo McCulloch--Pitts batch lanes."""

from __future__ import annotations

import ctypes
import importlib
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, SupportsFloat, cast

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.backend_order import with_floor
from sc_neurocore.accel.backend_selection import select_backend_order
from sc_neurocore.accel.julia.kernel import JuliaKernel
from sc_neurocore.accel.mojo.isa_baseline import MOJO_TARGET_CPU
from sc_neurocore.accel.mojo.native_library import load_mojo_library
from sc_neurocore.accel.native_kernel import open_native_kernel
from sc_neurocore.accel.optional_lane import OptionalLane

McCullochPittsResult = tuple[npt.NDArray[np.uint8], int]
KERNEL = "mcculloch_pitts_absolute_inhibition_batch"
_AUTO_BACKENDS = with_floor("python")
_INT32_MAX = (1 << 31) - 1


class _EngineRunner(Protocol):
    """Typed PyO3 batch boundary."""

    def __call__(
        self,
        theta: int,
        excitatory_counts: npt.NDArray[np.int64],
        inhibitory_flags: npt.NDArray[np.uint8],
    ) -> tuple[npt.NDArray[np.uint8], int]: ...


def _load_engine_runner() -> _EngineRunner:
    """Return the installed Rust engine's full-contract batch function."""
    engine = importlib.import_module("sc_neurocore_engine")
    return cast(_EngineRunner, engine.py_mcculloch_pitts_evaluate_batch)


try:
    _engine_evaluate: _EngineRunner | None = _load_engine_runner()
    _HAS_RUST = True
except (ImportError, AttributeError):
    _engine_evaluate = None
    _HAS_RUST = False

_ACCEL_ROOT = Path(__file__).resolve().parent
_C_ARGUMENTS = [
    ctypes.c_int64,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int64,
    ctypes.c_void_p,
]


def _open_go() -> Callable[..., int]:
    """Open the C function of the Go library."""
    return open_native_kernel(
        _ACCEL_ROOT / "go" / "neurons" / "mcculloch_pitts" / "libmcculloch_pitts.so",
        "mcculloch_pitts_evaluate_c",
        _C_ARGUMENTS,
        build="go build -buildmode=c-shared -o libmcculloch_pitts.so .",
    ).require()


def _open_mojo() -> Callable[..., int]:
    """Open the C function of the Mojo library."""
    return open_native_kernel(
        _ACCEL_ROOT / "mojo" / "kernels" / "libmcculloch_pitts.so",
        "mcculloch_pitts_evaluate_c",
        _C_ARGUMENTS,
        build=(
            f"mojo build --emit shared-lib --target-cpu {MOJO_TARGET_CPU} "
            "-o libmcculloch_pitts.so mcculloch_pitts.mojo"
        ),
        load=load_mojo_library,
    ).require()


_JULIA = OptionalLane(
    "Julia McCulloch-Pitts module",
    JuliaKernel(
        _ACCEL_ROOT / "julia" / "neurons" / "mcculloch_pitts.jl", "McCullochPittsAccel"
    ).require,
)
_GO = OptionalLane("Go McCulloch-Pitts library", _open_go)
_MOJO = OptionalLane("Mojo McCulloch-Pitts library", _open_mojo)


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
    """Return whether one public execution lane is ready."""
    if backend == "rust":
        return _HAS_RUST and _engine_evaluate is not None
    if backend == "julia":
        return ensure_julia_loaded()
    if backend == "go":
        return ensure_go_loaded()
    if backend == "mojo":
        return ensure_mojo_loaded()
    return backend == "python"


def auto_backend() -> str:
    """Choose the first available lane from committed measured evidence."""
    ordered = select_backend_order(KERNEL, static=_AUTO_BACKENDS)
    return next((backend for backend in ordered if backend_available(backend)), "python")


def normalise_result(result: object, *, expected_length: int) -> McCullochPittsResult:
    """Reject malformed native output before returning the public binary trace."""
    native = cast(Any, result)
    if isinstance(result, tuple) and len(result) == 2:
        events, event_count = result
    elif hasattr(result, "events") and hasattr(result, "event_count"):
        events = native.events
        event_count = native.event_count
    else:
        raise FloatingPointError("McCulloch-Pitts backend returned a malformed result.")
    try:
        values = np.asarray(events, dtype=np.float64)
        count_float = float(cast(SupportsFloat, event_count))
    except (TypeError, ValueError, OverflowError) as exc:
        raise FloatingPointError("McCulloch-Pitts backend returned non-numeric output.") from exc
    if values.ndim != 1 or values.shape != (expected_length,):
        raise FloatingPointError("McCulloch-Pitts backend returned a malformed event trace.")
    if not np.isfinite(values).all() or not np.isin(values, (0.0, 1.0)).all():
        raise FloatingPointError("McCulloch-Pitts backend returned non-binary events.")
    if (
        isinstance(event_count, (bool, np.bool_))
        or not math_is_finite_integer(count_float)
        or not 0 <= count_float <= expected_length
    ):
        raise FloatingPointError("McCulloch-Pitts backend returned an invalid event count.")
    count = int(count_float)
    normalised = np.ascontiguousarray(values, dtype=np.uint8)
    if count != int(np.sum(normalised, dtype=np.int64)):
        raise FloatingPointError(
            "McCulloch-Pitts backend event count disagrees with its event trace."
        )
    return normalised, count


def math_is_finite_integer(value: float) -> bool:
    """Return whether a converted backend scalar is finite and integral."""
    return bool(np.isfinite(value) and value.is_integer())


def evaluate_rust(
    theta: int,
    counts: npt.NDArray[np.int64],
    flags: npt.NDArray[np.uint8],
) -> McCullochPittsResult:
    """Evaluate the complete batch through the production Rust engine."""
    if _engine_evaluate is None:
        raise RuntimeError("Rust McCulloch-Pitts engine is unavailable.")
    return normalise_result(
        _engine_evaluate(theta, counts, flags),
        expected_length=len(counts),
    )


def evaluate_julia(
    theta: int,
    counts: npt.NDArray[np.int64],
    flags: npt.NDArray[np.uint8],
) -> McCullochPittsResult:
    """Evaluate the complete batch through the committed Julia module."""
    result = _JULIA.require().evaluate_batch(theta, counts, flags)
    return normalise_result(result, expected_length=len(counts))


def _evaluate_c(
    kernel: Callable[..., int],
    lane: str,
    theta: int,
    counts: npt.NDArray[np.int64],
    flags: npt.NDArray[np.uint8],
) -> McCullochPittsResult:
    """Evaluate the C function of one library on contiguous rows of its two column types."""
    rows = counts.astype(np.int64, order="C", casting="safe", copy=False)
    vetoes = flags.astype(np.uint8, order="C", casting="safe", copy=False)
    output = np.empty(rows.shape, dtype=np.uint8)
    event_count = -1
    # The kernel reads one flag for each count, and an integer of the C function has 64 bits.
    if rows.ndim == 1 and vetoes.shape == rows.shape and 1 <= theta <= _INT32_MAX:
        event_count = kernel(
            theta, rows.ctypes.data, vetoes.ctypes.data, len(rows), output.ctypes.data
        )
    if event_count < 0:
        raise FloatingPointError(f"{lane} McCulloch-Pitts kernel rejected the contract.")
    return normalise_result((output, event_count), expected_length=len(rows))


def evaluate_go(
    theta: int,
    counts: npt.NDArray[np.int64],
    flags: npt.NDArray[np.uint8],
) -> McCullochPittsResult:
    """Evaluate the Go recurrence through its generated C ABI."""
    return _evaluate_c(_GO.require(), "Go", theta, counts, flags)


def evaluate_mojo(
    theta: int,
    counts: npt.NDArray[np.int64],
    flags: npt.NDArray[np.uint8],
) -> McCullochPittsResult:
    """Evaluate the Mojo recurrence through its shared-library ABI."""
    return _evaluate_c(_MOJO.require(), "Mojo", theta, counts, flags)


def evaluator(
    backend: str,
) -> Callable[[int, npt.NDArray[np.int64], npt.NDArray[np.uint8]], McCullochPittsResult]:
    """Return the batch function of a native lane that is ready.

    Parameters
    ----------
    backend : str
        ``"rust"``, ``"julia"``, ``"go"`` or ``"mojo"``.

    Returns
    -------
    Callable[[int, npt.NDArray[np.int64], npt.NDArray[np.uint8]], McCullochPittsResult]
        The function that takes the threshold, the counts and the inhibitory flags.

    Raises
    ------
    RuntimeError
        If the lane is not ready on this host, or there is no native lane of that name.
    """
    runner = {
        "rust": evaluate_rust,
        "julia": evaluate_julia,
        "go": evaluate_go,
        "mojo": evaluate_mojo,
    }.get(backend)
    if runner is None or not backend_available(backend):
        raise RuntimeError(f"{backend.title()} McCulloch-Pitts backend is unavailable.")
    return runner


__all__ = [
    "KERNEL",
    "auto_backend",
    "backend_available",
    "ensure_go_loaded",
    "ensure_julia_loaded",
    "ensure_mojo_loaded",
    "evaluate_go",
    "evaluate_julia",
    "evaluate_mojo",
    "evaluate_rust",
    "evaluator",
    "normalise_result",
]
