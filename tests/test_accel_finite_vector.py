# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the check of the input traces of the neuron backends

"""A trace reaches a backend as one contiguous row of finite numbers, or the refusal names the argument."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from sc_neurocore.accel.finite_vector import C_INT_MAX, finite_vector


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ([1, 2, 3], [1.0, 2.0, 3.0]),
        (np.arange(8, dtype=np.float32)[::3], [0.0, 3.0, 6.0]),
        (2.5, [2.5]),
        ([], []),
    ],
    ids=["integers of a list", "every third 32-bit number", "one number", "no sample"],
)
def test_a_trace_becomes_one_row_of_64_bit_numbers(given: object, expected: list[float]) -> None:
    """The values stay the same and the memory is contiguous, as the native kernels need it."""
    trace = finite_vector(np.asarray(given), "current")
    assert trace.tolist() == expected
    assert trace.dtype == np.float64
    assert trace.flags.c_contiguous


def test_a_trace_that_is_already_in_order_is_not_copied() -> None:
    """A long trace costs no second array."""
    current = np.linspace(0.0, 1.0, 16)
    assert np.shares_memory(finite_vector(current, "current"), current)


def test_a_table_is_refused_with_its_shape() -> None:
    """Two rows are not one trace."""
    with pytest.raises(ValueError, match=r"^stim1 must be one-dimensional: got shape \(2, 3\)$"):
        finite_vector(np.zeros((2, 3)), "stim1")


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_a_value_that_is_not_finite_is_refused(value: float) -> None:
    """One such value would spread through every later step of a recurrence."""
    with pytest.raises(ValueError, match="^xi must contain only finite values$"):
        finite_vector([0.0, value, 0.0], "xi")


def test_a_trace_longer_than_the_count_of_a_kernel_is_refused_before_it_is_copied() -> None:
    """One value stands for all samples here; a copy of them would take 16 GiB."""
    too_long = np.broadcast_to(np.asarray([1.0]), (C_INT_MAX + 1,))
    tracemalloc.start()
    try:
        with pytest.raises(
            ValueError, match="^p_ext length must be at most 2147483647: got 2147483648$"
        ):
            finite_vector(too_long, "p_ext", C_INT_MAX)
        assert tracemalloc.get_traced_memory()[1] < 1_000_000
    finally:
        tracemalloc.stop()


def test_a_trace_of_the_longest_length_passes() -> None:
    """The limit itself is still a length that the kernel counts."""
    assert finite_vector([1.0, 2.0], "xi", 2).size == 2
