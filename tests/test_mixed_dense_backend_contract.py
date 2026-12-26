# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — limits of the mixed-precision dense backends

"""Every backend of the Q8.8 × Q16.16 dense kernel returns what the Python floor returns, or refuses with the same words.

The accelerators are the real ones of this host. A Go or Mojo library that was not built is a skip here and a failure
in the hosted run, which builds both.
"""

from __future__ import annotations

import ctypes
import functools
import os

import numpy as np
import numpy.typing as npt
import pytest

from sc_neurocore.accel.mixed_dense_contract import contract_mixed_dense
from sc_neurocore.compiler.mixed_dense_kernel import (
    available_backends,
    mixed_dense_forward_batch,
)
from tests.julia_requirement import require_julia

_BACKENDS = ("python", "rust", "julia", "go", "mojo")
_WEIGHT = np.iinfo(np.int16)
_INPUT = np.iinfo(np.int32)
#: With the lowest weights and inputs the sum of this many products is the last one below 2**63.
_LONGEST_ROW = (1 << 17) - 1


@functools.cache
def _available() -> dict[str, bool]:
    return available_backends()


def _require(backend: str) -> str:
    """Return ``backend``, or skip when this host does not have it and the run does not demand it."""
    switch = {"rust": "ENGINE"}.get(backend, backend.upper())
    if backend == "julia":
        require_julia()
    if not _available()[backend] and os.environ.get(f"SC_NEUROCORE_REQUIRE_{switch}") != "1":
        pytest.skip(f"the {backend} backend is not built on this host")
    return backend


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(
    ("weights", "inputs", "shape", "expected"),
    [
        pytest.param(
            [_WEIGHT.max, _WEIGHT.min],
            [_INPUT.max, _INPUT.min],
            (1, 2),
            [[[_INPUT.max]], [[True]], [[False]]],
            id="the outermost codes saturate",
        ),
        pytest.param(
            np.full(_LONGEST_ROW, _WEIGHT.min),
            np.full(_LONGEST_ROW, _INPUT.min),
            (1, _LONGEST_ROW),
            [[[_INPUT.max]], [[True]], [[False]]],
            id="the largest sum of 64 bits",
        ),
        pytest.param(
            [1, -1],
            [255, -1],
            (2, 1),
            [[[0, -1], [-1, 0]], [[False, False], [False, False]], [[True, False], [False, True]]],
            id="products below one code",
        ),
        pytest.param(
            np.array([[256.0], [512.0]]),
            np.array([[3], [4], [5]], dtype=np.uint64),
            (np.int8(2), np.uint8(1)),
            [[[3, 6], [4, 8], [5, 10]], [[False, False]] * 3, [[False, False]] * 3],
            id="numbers of other types and shapes",
        ),
        pytest.param(256, 512, (1, 1), [[[512]], [[False]], [[False]]], id="numbers without a row"),
        pytest.param(
            [256],
            np.arange(300),
            (np.int8(1), np.int8(1)),
            [[[value] for value in range(300)], [[False]] * 300, [[False]] * 300],
            id="more rows than the type of the shape can count",
        ),
    ],
)
def test_backends_agree_at_the_bounds(
    backend: str,
    weights: npt.ArrayLike,
    inputs: npt.ArrayLike,
    shape: tuple[int, int],
    expected: list[list[list[int]]],
) -> None:
    """Results at the limits of both formats and of the 64-bit sum are the exact ones."""
    result = mixed_dense_forward_batch(weights, inputs, *shape, backend=_require(backend))
    assert result.outputs_q1616.dtype == np.int32
    assert result.overflow.dtype == result.underflow.dtype == np.bool_
    answer = [result.outputs_q1616.tolist(), result.overflow.tolist(), result.underflow.tolist()]
    assert answer == expected


@pytest.mark.parametrize("backend", _BACKENDS)
def test_backends_return_no_row_for_an_empty_batch(backend: str) -> None:
    """A batch without a row has an answer without a row, still one column for each output."""
    result = mixed_dense_forward_batch([1, 2, 3, 4], [], 2, 2, backend=_require(backend))
    assert result.outputs_q1616.shape == result.overflow.shape == result.underflow.shape == (0, 2)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(
    ("weights", "inputs", "shape", "reason"),
    [
        ([40000], [1], (1, 1), "Q8.8 weights must be whole numbers from -32768 to 32767"),
        ([0.5], [1], (1, 1), "Q8.8 weights must be whole numbers from -32768 to 32767"),
        ([1], [1 << 31], (1, 1), "Q16.16 inputs must be whole numbers from -2147483648 to 214748"),
        ([1], [np.nan], (1, 1), "Q16.16 inputs must be whole numbers from -2147483648 to 214748"),
        ([1], [1], (1, 0), "n_outputs and n_inputs must be positive, got 1, 0"),
        ([1] * 6, [1] * 3, (-2, -3), "n_outputs and n_inputs must be positive, got -2, -3"),
        ([1, 1], [1], (1, 1), r"weights length must be n_outputs \* n_inputs \(1\): got 2"),
        ([1, 1], [1, 1, 1], (1, 2), "inputs length 3 is not a multiple of n_inputs 2"),
        (
            np.full(_LONGEST_ROW + 1, _WEIGHT.min),
            np.full(_LONGEST_ROW + 1, _INPUT.min),
            (1, _LONGEST_ROW + 1),
            "mixed-dense accumulation can exceed int64",
        ),
    ],
)
def test_backends_refuse_the_same_batches(
    backend: str,
    weights: npt.ArrayLike,
    inputs: npt.ArrayLike,
    shape: tuple[int, int],
    reason: str,
) -> None:
    """A batch that a compiled kernel would cut, wrap or divide by zero never reaches it."""
    with pytest.raises(ValueError, match=f"^{reason}"):
        mixed_dense_forward_batch(weights, inputs, *shape, backend=_require(backend))


def test_a_library_that_declines_a_checked_batch_is_an_error() -> None:
    """The status of a library is read: ``abs`` of the C library answers 1 for one output."""
    with pytest.raises(RuntimeError, match="declined a checked batch: status 1$"):
        contract_mixed_dense(ctypes.CDLL(None).abs, [256], [512], 1, 1)
