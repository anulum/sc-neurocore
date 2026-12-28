# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — One validated bit conversion for the core package

"""Bind the single validated conversion of caller input to one byte per bit.

The cross-correlation diagnostics and the bipolar primitives use the same
function; each states the shape rule it needs. Packed words have a check of their
own, which the native bridge and the forward passes share.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore._packed_words import as_packed_words
from sc_neurocore.core import bipolar, estimate_scc, sc_correlation
from sc_neurocore.core.bit_input import as_bit_array

_REFERENCE_A = np.array([[1, 0, 1, 1], [0, 0, 1, 0]], dtype=np.uint8)
_REFERENCE_B = np.array([[1, 1, 0, 1], [0, 1, 0, 0]], dtype=np.uint8)


def test_one_conversion_serves_both_core_modules() -> None:
    """Neither module keeps a private copy of the conversion."""
    assert not hasattr(bipolar, "_as_bit_array")
    assert not hasattr(sc_correlation, "_as_bit_array")
    assert vars(bipolar)["as_bit_array"] is as_bit_array
    assert vars(sc_correlation)["as_bit_array"] is as_bit_array


def test_shape_rule_is_the_callers() -> None:
    """The diagnostics need a stream; the bipolar primitives take any shape."""
    assert as_bit_array(_REFERENCE_A, "bits").shape == (2, 4)
    with pytest.raises(ValueError, match="bits must be one-dimensional"):
        as_bit_array(_REFERENCE_A, "bits", one_dimensional=True)
    with pytest.raises(ValueError, match="bits_a must be one-dimensional"):
        estimate_scc(_REFERENCE_A, _REFERENCE_B)
    with pytest.raises(ValueError, match="bits must be one-dimensional"):
        as_bit_array([[0, 1], [1]], "bits", one_dimensional=True)
    assert as_bit_array([True, False], "bits", one_dimensional=True).tolist() == [1, 0]


@pytest.mark.parametrize("one_dimensional", [False, True])
def test_result_never_shares_memory_with_the_input(one_dimensional: bool) -> None:
    """Input that already holds one byte per bit is copied, not returned."""
    bits = np.array([1, 0, 1], dtype=np.uint8)
    result = as_bit_array(bits, "bits", one_dimensional=one_dimensional)
    assert result is not bits
    assert not np.shares_memory(result, bits)
    result[0] = 0
    assert bits.tolist() == [1, 0, 1]


def test_only_who_asks_for_it_gets_an_empty_array() -> None:
    """The element type is checked in an empty array as well."""
    empty = as_bit_array(np.zeros((2, 0)), "bits", allow_empty=True)
    assert empty.shape == (2, 0)
    assert empty.dtype == np.uint8
    with pytest.raises(ValueError, match="bits must be non-empty"):
        as_bit_array(np.zeros((2, 0)), "bits")
    with pytest.raises(ValueError, match="bits must be a boolean, integer or real array"):
        as_bit_array(np.array([], dtype=object), "bits", allow_empty=True)


@pytest.mark.parametrize(
    ("words", "expected"),
    [
        (np.array([[-1, 3]], dtype=np.int64), [[2**64 - 1, 3]]),
        (np.array([7], dtype=np.uint8), [7]),
        ([[2**64 - 1], [1]], [[2**64 - 1], [1]]),
        ([np.uint64(2**63), np.int64(1)], [2**63, 1]),
        ([], []),
        (np.zeros((0, 2)), np.zeros((0, 2)).tolist()),
    ],
    ids=["signed", "bytes", "both-sides-of-2**63", "numpy-integers", "no-words", "no-rows"],
)
def test_packed_words_keep_their_bits_and_shape(words: Any, expected: list[Any]) -> None:
    """Integers of any size are words, also where NumPy alone would read real numbers."""
    packed = as_packed_words(words, "words")
    assert packed.dtype == np.uint64
    assert packed.tolist() == expected
    assert packed.shape == np.shape(words)


def test_packed_words_that_need_no_conversion_are_not_copied() -> None:
    """Large weights pass through as they are."""
    words = np.arange(4, dtype=np.uint64)
    assert np.shares_memory(as_packed_words(words, "words"), words)


@pytest.mark.parametrize(
    "words",
    [np.array([0.5]), [0.5, 0.9], [2**64 - 1, 0.5], [1.0], np.array([True]), [True], ["1"], None],
    ids=["array", "list", "mixed", "whole", "boolean", "boolean-list", "text", "nothing"],
)
def test_a_word_that_is_no_integer_is_refused(words: Any) -> None:
    """A real number would lose its fraction and stand for other bits."""
    with pytest.raises(TypeError, match="^words must be integers, got "):
        as_packed_words(words, "words")


@pytest.mark.parametrize("words", [[-1], [2**63, -1], [2**64]])
def test_an_integer_in_a_list_has_to_fit_a_word(words: list[int]) -> None:
    """A list has no type that would say which bits a negative number stands for."""
    with pytest.raises(OverflowError):
        as_packed_words(words, "words")


def test_rows_of_words_have_one_length() -> None:
    """NumPy can store nothing else."""
    with pytest.raises(ValueError, match="inhomogeneous"):
        as_packed_words([[1, 2], [3]], "words")
