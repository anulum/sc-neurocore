# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Rust rule-layer bridge tests

"""Runtime regressions through the built statistical PyO3 interfaces."""

from __future__ import annotations

import math
from importlib import import_module
from types import ModuleType

import numpy as np
import pytest


@pytest.fixture
def engine_module() -> ModuleType:
    """Load the actual engine extension rather than a Python fallback."""
    module = import_module("sc_neurocore_engine.sc_neurocore_engine")
    assert isinstance(module, ModuleType)
    return module


@pytest.fixture
def doctor_module() -> ModuleType:
    """Load the separately built stochastic-doctor extension."""
    module = import_module("stochastic_doctor_core")
    assert isinstance(module, ModuleType)
    return module


@pytest.mark.parametrize(
    "name",
    [
        "py_inject_bitflip_u8",
        "py_inject_stuck_at_0_u8",
        "py_inject_stuck_at_1_u8",
        "py_inject_dropout_u8",
        "py_inject_gaussian_u8",
    ],
)
@pytest.mark.parametrize("rate", [float("nan"), float("inf"), float("-inf")])
def test_invalid_fault_rates_preserve_python_inputs(
    engine_module: ModuleType, name: str, rate: float
) -> None:
    """Non-finite fault arguments are deterministic no-ops across the native API."""
    original = np.array([0, 1, 1, 0], dtype=np.uint8)
    result, changed = getattr(engine_module, name)(original, rate, 7)
    np.testing.assert_array_equal(result, original)
    np.testing.assert_array_equal(original, [0, 1, 1, 0])
    assert changed == 0


@pytest.mark.parametrize("order,delay", [(0, 1), (2, 0), (-3, 1)])
def test_entropy_refuses_an_embedding_without_samples(
    engine_module: ModuleType, order: int, delay: int
) -> None:
    """An order or delay below 1 is refused with the message of the Python function."""
    with pytest.raises(ValueError, match=f"at least 1, got order={order}, delay={delay}"):
        engine_module.py_permutation_entropy(np.array([0, 1, 0], dtype=np.int32), order, delay)


def test_entropy_of_single_samples_is_zero(engine_module: ModuleType) -> None:
    """One sample has only one order."""
    assert engine_module.py_permutation_entropy(np.array([0, 1, 0], dtype=np.int32), 1, 1) == 0.0


@pytest.mark.parametrize("order", [16, 17, 32, 64, 171])
def test_entropy_large_binary_patterns_match_analytic_reference(
    engine_module: ModuleType, order: int
) -> None:
    """Two distinct binary ordinal windows have one bit of unnormalised entropy."""
    train = np.zeros(order + 1, dtype=np.int32)
    train[order // 2] = 1
    expected = math.log(2.0) / math.lgamma(order + 1)
    actual = engine_module.py_permutation_entropy(train, order, 1)
    assert actual == pytest.approx(expected, abs=1e-13)


def test_doctor_packed_prefix_and_capacity(doctor_module: ModuleType) -> None:
    """Dirty padding is ignored and overclaimed packed capacity returns NaN."""
    data = np.array([0xFFFFFFFFFFFFFFF5, 0xFFFFFFFFFFFFFFFF], dtype=np.uint64)
    assert doctor_module.py_scc_packed(data, data, 4) == 1.0
    assert math.isnan(
        doctor_module.py_scc_packed(np.zeros(1, dtype=np.uint64), np.zeros(1, dtype=np.uint64), 65)
    )


def test_doctor_boolean_byte_statistics(doctor_module: ModuleType) -> None:
    """Nonzero bytes represent one observation across correlation and precision."""
    a = np.array([2, 0, 128, 0], dtype=np.uint8)
    b = np.array([1, 0, 255, 0], dtype=np.uint8)
    assert doctor_module.py_scc_bytes(a, b) == 1.0
    probability, variance = doctor_module.py_precision_bytes(
        np.array([255, 0, 2, 0], dtype=np.uint8)
    )
    assert probability == 0.5
    assert variance == 0.0625


def test_doctor_correlation_refuses_streams_stored_by_columns(doctor_module: ModuleType) -> None:
    """One stream is one row, so a matrix in Fortran order is refused, not read as another."""
    streams = np.array([[1, 1, 1, 0], [0, 0, 1, 1], [1, 0, 1, 0]], dtype=np.uint8)
    correlations = doctor_module.py_scc_batch(streams).reshape(3, 3)
    assert correlations[0, 1] == doctor_module.py_scc_bytes(streams[0], streams[1])
    with pytest.raises(ValueError, match="C-contiguous"):
        doctor_module.py_scc_batch(np.asfortranarray(streams))


def test_doctor_histogram_uses_boolean_observations(doctor_module: ModuleType) -> None:
    """Byte histograms use the same nonzero normalisation as SCC and precision."""
    result = doctor_module.py_histogram(np.array([255, 0, 2, 0], dtype=np.uint8), 2)
    np.testing.assert_array_equal(result, [0, 2, 0])


@pytest.mark.parametrize("word_size", [2**44, 2**60, 2**64 - 1])
def test_doctor_histogram_raises_when_the_memory_cannot_hold_its_bins(
    doctor_module: ModuleType, word_size: int
) -> None:
    """A failed native allocation reaches Python as MemoryError and the process goes on."""
    with pytest.raises(MemoryError, match="word_size"):
        doctor_module.py_histogram(np.ones(5, dtype=np.uint8), word_size)
