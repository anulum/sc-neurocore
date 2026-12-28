# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — CORDIV engine-binding contracts

"""Installed-extension contracts for CORDIV and stream-length bindings."""

from __future__ import annotations

import importlib
from functools import partial
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from sc_neurocore.utils.bitstreams import adaptive_length
from tests.engine_requirement import require_engine

require_engine()
import sc_neurocore_engine as engine

extension = importlib.import_module("sc_neurocore_engine.sc_neurocore_engine")


def test_exported_function_names_signatures_and_namespace_are_stable() -> None:
    """The names, their signatures and their place in the package stay as they are."""
    assert extension.py_cordiv.__name__ == "py_cordiv"
    assert extension.py_cordiv.__text_signature__ == "(numerator, denominator)"
    assert extension.py_adaptive_length.__name__ == "py_adaptive_length"
    assert extension.py_adaptive_length.__text_signature__ == "(epsilon, confidence)"
    assert not hasattr(engine, "py_cordiv")
    assert not hasattr(engine, "py_adaptive_length")


def test_cordiv_recurrence_and_shortest_input_contract() -> None:
    """A silent denominator holds the bit before it; the shorter input ends the quotient."""
    numerator = np.array([1, 0, 0, 0, 1], dtype=np.uint8)
    denominator = np.array([1, 0, 1, 0], dtype=np.uint8)

    quotient = extension.py_cordiv(numerator, denominator)

    np.testing.assert_array_equal(quotient, np.array([1, 1, 0, 0], dtype=np.uint8))
    assert quotient.dtype == np.uint8
    assert not np.shares_memory(quotient, numerator)
    assert not np.shares_memory(quotient, denominator)


def test_empty_cordiv_inputs_return_a_distinct_empty_array() -> None:
    """No bits give no bits, in an array of its own."""
    numerator = np.array([], dtype=np.uint8)
    denominator = np.array([], dtype=np.uint8)

    quotient = extension.py_cordiv(numerator, denominator)

    assert quotient.shape == (0,)
    assert quotient.dtype == np.uint8
    assert not np.shares_memory(quotient, numerator)
    assert not np.shares_memory(quotient, denominator)


@pytest.mark.parametrize("position", ("numerator", "denominator"))
def test_noncontiguous_inputs_preserve_type_error_contract(position: str) -> None:
    """An array with gaps is refused as either input."""
    contiguous = np.ones(4, dtype=np.uint8)
    noncontiguous = np.arange(8, dtype=np.uint8)[::2]
    numerator = noncontiguous if position == "numerator" else contiguous
    denominator = noncontiguous if position == "denominator" else contiguous

    with pytest.raises(TypeError, match=r"^The given array is not contiguous or is misaligned\.$"):
        extension.py_cordiv(numerator, denominator)


@pytest.mark.parametrize(
    ("numerator", "denominator"),
    (
        (np.array([1, 0], dtype=np.int64), np.array([1, 1], dtype=np.uint8)),
        (np.array([[1, 0]], dtype=np.uint8), np.array([1, 1], dtype=np.uint8)),
    ),
)
def test_dtype_and_rank_mismatches_preserve_type_error_contract(
    numerator: NDArray[np.integer[Any]], denominator: NDArray[np.integer[Any]]
) -> None:
    """Another type of number and a second dimension are refused."""
    with pytest.raises(TypeError, match=r"^'ndarray' object is not an instance of 'ndarray'"):
        extension.py_cordiv(numerator, denominator)


def test_adaptive_length_gives_the_lengths_of_python() -> None:
    """Two hundred random requests within the limit have the same length in both languages."""
    rng = np.random.default_rng(5)
    lengths = set()
    for epsilon, confidence in zip(rng.uniform(0.011, 0.6, 200), rng.uniform(0.5, 0.99, 200)):
        length = extension.py_adaptive_length(epsilon, confidence)
        assert length == adaptive_length(0.5, float(epsilon), float(confidence))
        lengths.add(length)
    assert {64, 256, 4096} < lengths


def test_adaptive_length_warns_when_the_longest_stream_is_too_short() -> None:
    """The warning names the error that the longest stream keeps, as the one of Python does."""
    with pytest.warns(RuntimeWarning, match=r"with 65536 bits is 0\.00531$"):
        assert extension.py_adaptive_length(0.001, 0.95) == 65536
    with pytest.warns(RuntimeWarning, match=r"with 65536 bits is 0\.00531$"):
        assert adaptive_length(0.5, 0.001) == 65536


@pytest.mark.parametrize("epsilon", [0.0, -1.0, float("nan"), float("inf")])
def test_adaptive_length_refuses_an_error_without_a_meaning(epsilon: float) -> None:
    """The refusal has the words of the Python function."""
    for planned in (extension.py_adaptive_length, partial(adaptive_length, 0.5)):
        with pytest.raises(ValueError, match="^epsilon must be finite and positive, got "):
            planned(epsilon, 0.95)


@pytest.mark.parametrize("confidence", [0.0, 1.0, -0.5, float("nan")])
def test_adaptive_length_refuses_a_confidence_without_a_meaning(confidence: float) -> None:
    """A probability of exactly zero or one gives no bound."""
    with pytest.raises(ValueError, match=r"^confidence must be in \(0\.0, 1\.0\)$"):
        extension.py_adaptive_length(0.1, confidence)
