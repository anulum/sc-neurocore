# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mixed-precision Q8.8×Q16.16 dense MAC — bit-true reference + dispatch

"""Bit-true integer reference for the mixed-precision Q8.8 × Q16.16 dense MAC.

Weights are stored Q8.8 (``int16``), inputs and accumulators run Q16.16
(``int32`` codes). Each dense output contracts a weight row with an input vector
in an integer accumulator, divides by the Q8.8 weight scale (an arithmetic right
shift by the fractional width, which equals floor division for a power-of-two
scale) and saturates to the Q16.16 code range, raising explicit overflow and
underflow flags.

This is the integer branch of the mixed-precision pipeline (the per-tensor scale
folded so the accumulator divisor is exactly the weight scale — the production
Zynq/UltraScale+ contract). Because the whole path is exact integer arithmetic,
the Python floor and the Rust, Julia, Go and Mojo backends agree bit-for-bit;
the parity tolerance is exactly zero.

Accumulation contract
---------------------
The kernel accumulates in signed 64-bit integers. The caller must keep
``max|weight| * max|input| * n_inputs`` within ``int64`` range; every backend
checks this conservative bound up front and fails closed rather than wrapping.
A number that is not a code of its format is refused as well.
The Q16.16 saturation range is ``[-2**31, 2**31 - 1]``.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.backend_order import FASTEST_FIRST_BACKENDS
from sc_neurocore.accel.backend_selection import select_backend_order
from sc_neurocore.accel.mixed_dense_contract import mixed_dense_codes

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

#: Fractional bit width of the Q8.8 weight format (the accumulator divisor shift).
WEIGHT_FRACTION = 8
#: Saturation bounds of the Q16.16 accumulator code range.
ACCUM_MIN = -(1 << 31)
ACCUM_MAX = (1 << 31) - 1


@dataclass(frozen=True)
class MixedDenseBatchResult:
    """Per-element results of a batched mixed-precision dense contraction.

    Each array has shape ``(n_batch, n_outputs)``.

    Attributes
    ----------
    outputs_q1616 : npt.NDArray[np.int32]
        Saturated Q16.16 accumulator codes, ``int32``.
    overflow : npt.NDArray[np.bool_]
        ``True`` where the accumulator left the Q16.16 range, ``bool_``.
    underflow : npt.NDArray[np.bool_]
        ``True`` where a non-zero contraction rounded to zero without
        overflowing, ``bool_``.
    """

    outputs_q1616: npt.NDArray[np.int32]
    overflow: npt.NDArray[np.bool_]
    underflow: npt.NDArray[np.bool_]


def mixed_dense_forward_batch_q88_q1616(
    weights_q88: npt.ArrayLike,
    inputs_q1616: npt.ArrayLike,
    n_outputs: int,
    n_inputs: int,
) -> MixedDenseBatchResult:
    """Pure-Python batched mixed-precision dense MAC — the bit-true floor reference.

    A :class:`ValueError` says when shapes are inconsistent, a number is not a code of
    its format or the accumulation can exceed ``int64``.

    Parameters
    ----------
    weights_q88 : npt.ArrayLike
        Row-major ``n_outputs * n_inputs`` Q8.8 weights (``int16`` range).
    inputs_q1616 : npt.ArrayLike
        Row-major ``n_batch * n_inputs`` Q16.16 input codes (``int32`` range).
    n_outputs : int
        Number of dense output channels.
    n_inputs : int
        Number of dense input channels.

    Returns
    -------
    MixedDenseBatchResult
        Per-batch, per-output saturated Q16.16 codes with overflow/underflow flags.
    """
    weights, inputs = mixed_dense_codes(weights_q88, inputs_q1616, n_outputs, n_inputs)
    weight_matrix = weights.astype(np.int64).reshape(n_outputs, n_inputs)
    input_matrix = inputs.astype(np.int64).reshape(-1, n_inputs)

    raw = input_matrix @ weight_matrix.T
    scaled = raw >> WEIGHT_FRACTION
    overflow = (scaled < ACCUM_MIN) | (scaled > ACCUM_MAX)
    underflow = (raw != 0) & (scaled == 0) & ~overflow
    outputs = np.clip(scaled, ACCUM_MIN, ACCUM_MAX).astype(np.int32)
    return MixedDenseBatchResult(
        outputs_q1616=outputs,
        overflow=overflow.astype(np.bool_),
        underflow=underflow.astype(np.bool_),
    )


def _result_from_mapping(
    payload: Mapping[str, npt.ArrayLike], n_batch: int, n_outputs: int
) -> MixedDenseBatchResult:
    """Convert a backend dict payload into a typed result with ``(n_batch, n_outputs)`` arrays."""
    shape = (n_batch, n_outputs)
    return MixedDenseBatchResult(
        outputs_q1616=np.ascontiguousarray(payload["outputs_q1616"], dtype=np.int32).reshape(shape),
        overflow=np.ascontiguousarray(payload["overflow"], dtype=np.bool_).reshape(shape),
        underflow=np.ascontiguousarray(payload["underflow"], dtype=np.bool_).reshape(shape),
    )


def _backend_python(
    weights_q88: npt.ArrayLike, inputs_q1616: npt.ArrayLike, n_outputs: int, n_inputs: int
) -> MixedDenseBatchResult:
    return mixed_dense_forward_batch_q88_q1616(weights_q88, inputs_q1616, n_outputs, n_inputs)


def _n_batch(inputs_q1616: npt.ArrayLike, n_inputs: int) -> int:
    return np.asarray(inputs_q1616).size // operator.index(n_inputs)


def _backend_rust(
    weights_q88: npt.ArrayLike, inputs_q1616: npt.ArrayLike, n_outputs: int, n_inputs: int
) -> MixedDenseBatchResult:
    from sc_neurocore_engine import py_mixed_dense_forward_batch_q88_q1616

    weights, inputs = mixed_dense_codes(weights_q88, inputs_q1616, n_outputs, n_inputs)
    if inputs.size == 0:  # the engine declines a batch without a row
        return _backend_python(weights, inputs, n_outputs, n_inputs)
    payload = py_mixed_dense_forward_batch_q88_q1616(weights, inputs, n_outputs, n_inputs)
    return _result_from_mapping(payload, _n_batch(inputs, n_inputs), n_outputs)


def _backend_julia(
    weights_q88: npt.ArrayLike, inputs_q1616: npt.ArrayLike, n_outputs: int, n_inputs: int
) -> MixedDenseBatchResult:
    from sc_neurocore.accel.julia.mixed_dense import mixed_dense_forward_batch as julia_batch

    payload = julia_batch(weights_q88, inputs_q1616, n_outputs, n_inputs)
    return _result_from_mapping(payload, _n_batch(inputs_q1616, n_inputs), n_outputs)


def _backend_go(
    weights_q88: npt.ArrayLike, inputs_q1616: npt.ArrayLike, n_outputs: int, n_inputs: int
) -> MixedDenseBatchResult:
    from sc_neurocore.accel.go.mixed_dense import mixed_dense_forward_batch as go_batch

    payload = go_batch(weights_q88, inputs_q1616, n_outputs, n_inputs)
    return _result_from_mapping(payload, _n_batch(inputs_q1616, n_inputs), n_outputs)


def _backend_mojo(
    weights_q88: npt.ArrayLike, inputs_q1616: npt.ArrayLike, n_outputs: int, n_inputs: int
) -> MixedDenseBatchResult:
    from sc_neurocore.accel.mojo.mixed_dense import mixed_dense_forward_batch as mojo_batch

    payload = mojo_batch(weights_q88, inputs_q1616, n_outputs, n_inputs)
    return _result_from_mapping(payload, _n_batch(inputs_q1616, n_inputs), n_outputs)


_BACKEND_DISPATCH: dict[
    str,
    Callable[[npt.ArrayLike, npt.ArrayLike, int, int], MixedDenseBatchResult],
] = {
    "python": _backend_python,
    "rust": _backend_rust,
    "julia": _backend_julia,
    "go": _backend_go,
    "mojo": _backend_mojo,
}


def available_backends() -> dict[str, bool]:
    """Probe which acceleration backends can run the mixed-dense kernel.

    Returns
    -------
    dict[str, bool]
        Mapping of backend name to availability, in fastest-first order. The
        ``python`` floor is always ``True``.
    """
    status: dict[str, bool] = {}
    probe_weights = np.ones(1, dtype=np.int16)
    probe_inputs = np.ones(1, dtype=np.int32)
    for name in FASTEST_FIRST_BACKENDS:
        if name == "python":
            status[name] = True
            continue
        try:
            _BACKEND_DISPATCH[name](probe_weights, probe_inputs, 1, 1)
            status[name] = True
        except (ImportError, OSError, RuntimeError):
            status[name] = False
    return status


def mixed_dense_forward_batch(
    weights_q88: npt.ArrayLike,
    inputs_q1616: npt.ArrayLike,
    n_outputs: int,
    n_inputs: int,
    *,
    backend: str = "auto",
) -> MixedDenseBatchResult:
    """Run the batched mixed-precision dense MAC through the fastest available backend.

    Every backend refuses the same batches as :func:`mixed_dense_forward_batch_q88_q1616`.

    Parameters
    ----------
    weights_q88 : npt.ArrayLike
        Row-major ``n_outputs * n_inputs`` Q8.8 weights (``int16`` range).
    inputs_q1616 : npt.ArrayLike
        Row-major ``n_batch * n_inputs`` Q16.16 input codes (``int32`` range).
    n_outputs : int
        Number of dense output channels.
    n_inputs : int
        Number of dense input channels.
    backend : str, default="auto"
        ``"auto"`` (default) selects the fastest available backend in
        :data:`FASTEST_FIRST_BACKENDS` order. A specific name forces that backend.

    Returns
    -------
    MixedDenseBatchResult
        Bit-identical to the Python floor for every backend.

    Raises
    ------
    ValueError
        If ``backend`` is not a known name; an explicitly requested backend
        that is unavailable raises :class:`ImportError`.
    """
    if backend != "auto":
        if backend not in _BACKEND_DISPATCH:
            raise ValueError(
                f"unknown backend {backend!r}; choose from {('auto', *FASTEST_FIRST_BACKENDS)}"
            )
        return _BACKEND_DISPATCH[backend](weights_q88, inputs_q1616, n_outputs, n_inputs)
    *accelerators, _floor = select_backend_order("mixed_dense_forward_batch_q88_q1616")
    for name in accelerators:
        try:
            return _BACKEND_DISPATCH[name](weights_q88, inputs_q1616, n_outputs, n_inputs)
        except (ImportError, OSError, RuntimeError):
            continue
    return _backend_python(weights_q88, inputs_q1616, n_outputs, n_inputs)


__all__ = [
    "ACCUM_MAX",
    "ACCUM_MIN",
    "FASTEST_FIRST_BACKENDS",
    "WEIGHT_FRACTION",
    "MixedDenseBatchResult",
    "available_backends",
    "mixed_dense_forward_batch",
    "mixed_dense_forward_batch_q88_q1616",
]
