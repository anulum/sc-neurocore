# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Results of the core-engine bridge with the compiled engine

"""Results of the core-engine bridge with the compiled engine, held against those without it."""

from __future__ import annotations

from types import ModuleType

import numpy as np
import pytest

from sc_neurocore._native import core_engine_bridge

ALTERNATING = 0xAAAA_AAAA_AAAA_AAAA
COMPLEMENT = 0x5555_5555_5555_5555
ONES = 0xFFFF_FFFF_FFFF_FFFF


def test_every_operation_has_its_known_value_with_and_without_the_engine(
    native_bridge: ModuleType, plain_bridge: ModuleType
) -> None:
    """Scalar, packed and NumPy operations give the same known values on both paths."""
    assert native_bridge.is_available() is True
    assert plain_bridge.is_available() is False
    for bridge in (native_bridge, plain_bridge):
        assert bridge.sc_multiply(0b1010, 0b1100) == 0b1000
        assert bridge.sc_mux(0xAAAA_AAAA, 0x5555_5555, 0xFFFF_FFFF) == 0xAAAA_AAAA
        assert bridge.sc_mux(0xAAAA_AAAA, 0x5555_5555, 0) == 0x5555_5555
        assert bridge.sc_popcount(0b101101) == 4
        assert bridge.sc_popcount64((1 << 63) | 0b101) == 3
        assert bridge.sc_popcount_packed([0b1010, 0b1111]) == 6
        packed = np.array([0xF0F0_F0F0_F0F0_F0F0, ALTERNATING], dtype=np.uint64)
        assert bridge.sc_popcount_packed_np(packed) == 64


def test_the_correlation_of_packed_streams_has_its_known_value(
    native_bridge: ModuleType, plain_bridge: ModuleType
) -> None:
    """Equal streams correlate fully, opposite ones inversely, and a constant one not at all."""
    for bridge in (native_bridge, plain_bridge):
        for other, expected in ((ALTERNATING, 1.0), (COMPLEMENT, -1.0), (ONES, 0.0)):
            assert bridge.sc_scc_packed([ALTERNATING], [other]) == pytest.approx(expected)
            first = np.array([ALTERNATING], dtype=np.uint64)
            second = np.array([other], dtype=np.uint64)
            assert bridge.sc_scc_packed_np(first, second) == pytest.approx(expected)
        # Only the first 17 bits count; behind them the two streams are opposite.
        differing = (COMPLEMENT << 17 | (ALTERNATING & 0x1FFFF)) & ONES
        assert bridge.sc_scc_packed([ALTERNATING], [differing], bit_length=17) == pytest.approx(1.0)


@pytest.mark.parametrize("bit_length", [1, 64, 65, 200])
@pytest.mark.parametrize("threshold", [0, 1, 0x8000, 0xFFFF])
def test_the_engine_and_python_encode_the_same_stream(
    native_bridge: ModuleType, plain_bridge: ModuleType, threshold: int, bit_length: int
) -> None:
    """The packed words of the register are equal on both paths, and so are its single bits."""
    for seed in (1, 0xACE1, 0xFFFF):
        request = {"seed": seed, "threshold": threshold, "bit_length": bit_length}
        words = native_bridge.lfsr_encode_packed(**request)
        assert words.dtype == np.uint64
        assert words.tolist() == plain_bridge.lfsr_encode_packed(**request).tolist()
        bits = native_bridge.lfsr_encode_bits(**request)
        assert bits.shape == (bit_length,)
        assert bits.tolist() == [int(words[n // 64]) >> (n % 64) & 1 for n in range(bit_length)]


@pytest.mark.parametrize("threshold", [1, 4, 0x8000, 0xFFFF])
def test_a_whole_period_fires_once_for_every_state_below_the_threshold(
    native_bridge: ModuleType, threshold: int
) -> None:
    """A register of 16 bits passes each of the states 1 to 65535 once."""
    words = native_bridge.lfsr_encode_packed(seed=0xACE1, threshold=threshold, bit_length=0xFFFF)
    assert native_bridge.sc_popcount_packed_np(words) == threshold - 1


def test_empty_streams_have_no_correlation(
    native_bridge: ModuleType, plain_bridge: ModuleType
) -> None:
    """Empty lists and empty arrays give zero before anything is asked of the engine."""
    empty = np.array([], dtype=np.uint64)
    for bridge in (native_bridge, plain_bridge):
        assert bridge.sc_scc_packed([], []) == 0.0
        assert bridge.sc_scc_packed_np(empty, empty) == 0.0
        assert bridge.sc_popcount_packed([]) == 0


def test_mask_trailing_words_empty_input_is_stable() -> None:
    """Return an empty mask result for empty packed-word inputs."""
    assert core_engine_bridge._mask_trailing_words([], 64) == []


def test_python_scc_packed_degenerate_branches() -> None:
    """Cover degenerate pure-Python SCC denominator branches."""
    # A zero bit_length short-circuits to a zero correlation.
    assert core_engine_bridge._python_scc_packed([], [], bit_length=0) == 0.0
    # An under-counted bit_length pushes pa>1 so the denominator collapses to 0.
    assert core_engine_bridge._python_scc_packed([0b11], [0b01], bit_length=1) == 0.0
