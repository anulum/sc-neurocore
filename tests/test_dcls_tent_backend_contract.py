# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — limits of the learnable-delay tent backends

"""Every backend of the DCLS-max tent kernel returns what the Python floor returns, or refuses with the same words.

The accelerators are the real ones of this host. A Go or Mojo library that was not built is a skip here and a failure
in the hosted run, which builds both.
"""

from __future__ import annotations

import ctypes
import functools
import os
from typing import Any

import numpy as np
import pytest

from sc_neurocore.accel.dcls_tent_contract import contract_dcls_tent
from sc_neurocore.scpn.dcls_tent_kernel import available_backends, dcls_max_forward_batch
from tests.julia_requirement import require_julia

_BACKENDS = ("python", "rust", "julia", "go", "mojo")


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
def test_backends_agree_at_the_bounds(backend: str) -> None:
    """The lowest and the highest words, a narrow tap count and flags of a wide type give the exact arrays."""
    taps = 128
    count: Any = np.uint8(taps)
    spikes: Any = np.full((3, taps), 1 << 40)
    weights = np.repeat(np.array([[32767.0], [-32768.0], [-1.0]]), taps, axis=1)
    centres = np.array([[0], [32767], [127 << 8]])
    sigmas = np.array([32767, 32767, 1], dtype=np.uint64)
    result = dcls_max_forward_batch(
        spikes, weights, centres, sigmas, count, backend=_require(backend)
    )
    assert result.outputs_q88.tolist() == [32767, -32768, -1]
    assert result.accumulators_q16_16.tolist() == [536887295, -532676608, -256]
    assert result.overflow.tolist() == [True, True, False]
    assert result.active_tap_counts.tolist() == [taps] * 3
    assert result.max_gates_q88.tolist() == [256, 254, 256]
    assert [
        array.dtype
        for array in (
            result.outputs_q88,
            result.accumulators_q16_16,
            result.overflow,
            result.active_tap_counts,
            result.max_gates_q88,
        )
    ] == [np.int16, np.int32, np.bool_, np.int64, np.int16]


@pytest.mark.parametrize("backend", _BACKENDS)
def test_one_channel_takes_its_centre_and_its_width_as_numbers(backend: str) -> None:
    """A single number is one channel; the tap in its centre passes at full weight."""
    result = dcls_max_forward_batch([1], [256], 0, 512, 1, backend=_require(backend))
    assert result.outputs_q88.tolist() == [256]
    assert result.max_gates_q88.tolist() == [256]


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(
    ("batch", "reason"),
    [
        (([], [], [256], [512], 0), "n_taps must be positive, got 0"),
        (([1] * 2, [256] * 2, [0], [512], -2), "n_taps must be positive, got -2"),
        (([], [], [], [], 3), "DCLS batch requires at least one output channel"),
        (([1, 1], [256, 128], [256, 0], [512], 1), "centres/sigmas length mismatch: 2 vs 1"),
        (([1] * 3, [256] * 3, [256], [512], 2), r"DCLS batch .* \(2\): spikes=3, weights=3"),
        (([1] * 2, [256] * 3, [256], [512], 2), r"DCLS batch .* \(2\): spikes=2, weights=3"),
        (([1, 1], [256, 128], [256, 256], [512, 0], 1), "every DCLS sigma must be positive"),
        (([1], [256], [256], [-512], 1), "every DCLS sigma must be positive"),
        (([1], [0.9], [256], [512], 1), r"DCLS weights \(signed Q8.8 words\) must be whole"),
    ],
)
def test_backends_refuse_the_same_batches(
    backend: str, batch: tuple[Any, Any, Any, Any, int], reason: str
) -> None:
    """The refusal comes before the kernel, whose own error would differ from lane to lane."""
    with pytest.raises(ValueError, match=f"^{reason}"):
        dcls_max_forward_batch(*batch, backend=_require(backend))


def test_a_library_that_declines_a_checked_batch_is_an_error() -> None:
    """The status of a library is read: ``abs`` of the C library answers 1 for one channel."""
    with pytest.raises(RuntimeError, match="declined a checked batch: status 1$"):
        contract_dcls_tent(ctypes.CDLL(None).abs, [1], [256], [0], [512], 1)
