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
    native_bridge: ModuleType, plain_bridge: ModuleType, threshold: int
) -> None:
    """A register of 16 bits passes each of the states 1 to 65535 once, so it never holds 0."""
    for bridge in (native_bridge, plain_bridge):
        words = bridge.lfsr_encode_packed(seed=0xACE1, threshold=threshold, bit_length=0xFFFF)
        assert bridge.sc_popcount_packed_np(words) == threshold - 1


def test_empty_streams_have_no_correlation_and_no_quotient(
    native_bridge: ModuleType, plain_bridge: ModuleType
) -> None:
    """An empty stream of any kind is answered before a word is read, also beside a full one."""
    empty = np.array([], dtype=np.uint64)
    for bridge in (native_bridge, plain_bridge):
        assert bridge.sc_scc_packed_np(empty, empty) == 0.0
        assert bridge.sc_popcount_packed([]) == 0
        for nothing in ([], (), empty):
            for pair in ((nothing, nothing), (nothing, [ONES]), ([ONES], nothing)):
                assert bridge.sc_scc_packed(*pair) == 0.0
                assert bridge.sc_cordiv_packed(*pair) == []


@pytest.mark.parametrize("words", [[0], [5], [0, 0], [1, 2], [0, ONES, ALTERNATING]])
def test_the_functions_for_lists_take_an_array_of_the_same_words(
    native_bridge: ModuleType, plain_bridge: ModuleType, words: list[int]
) -> None:
    """An array gives what the list gives, also where its only word is zero."""
    array = np.array(words, dtype=np.uint64)
    other = [COMPLEMENT] * len(words)
    for bridge in (native_bridge, plain_bridge):
        assert bridge.sc_popcount_packed(array) == bridge.sc_popcount_packed(words)
        assert bridge.sc_scc_packed(array, other) == bridge.sc_scc_packed(words, other)
        assert bridge.sc_cordiv_packed(array, other) == bridge.sc_cordiv_packed(words, other)
        assert bridge.sc_cordiv_packed(other, array) == bridge.sc_cordiv_packed(other, words)


def test_the_functions_for_lists_refuse_words_that_are_no_integers(
    native_bridge: ModuleType, plain_bridge: ModuleType
) -> None:
    """A real number is refused on both paths, as its conversion would give it other bits."""
    for bridge in (native_bridge, plain_bridge):
        for call in (
            lambda words: bridge.sc_popcount_packed(words),
            lambda words: bridge.sc_scc_packed([1], words),
            lambda words: bridge.sc_cordiv_packed(words, [1]),
        ):
            with pytest.raises(TypeError, match="integer"):
                call([1.5])


@pytest.mark.parametrize("length", [4_096, 999_986, 1_280_000])
def test_rare_events_keep_their_correlation_in_long_streams(
    native_bridge: ModuleType, plain_bridge: ModuleType, length: int
) -> None:
    """One event in each stream is enough to tell avoidance from coincidence on both paths."""
    first, second = np.zeros((2, (length + 63) // 64), dtype=np.uint64)
    first[0], second[-1] = 1, 1
    for bridge in (native_bridge, plain_bridge):
        correlation = bridge.sc_scc_packed_np
        assert correlation(first, second, bit_length=length) == -1.0
        assert correlation(~first, ~second, bit_length=length) == -1.0
        assert correlation(first, first, bit_length=length) == 1.0
        assert bridge.sc_scc_packed(first.tolist(), second.tolist(), bit_length=length) == -1.0


def test_random_streams_have_the_same_correlation_on_both_paths(
    native_bridge: ModuleType, plain_bridge: ModuleType
) -> None:
    """Sixty pairs of 200 bits with different shares of ones agree to the last bit."""
    rng = np.random.default_rng(7)
    shares = rng.random((60, 2, 1))
    bits = (rng.random((60, 2, 256)) < shares).astype(np.uint8)
    words = np.packbits(bits, axis=2, bitorder="little").view("<u8").astype(np.uint64)
    answers = [plain_bridge.sc_scc_packed_np(a, b, bit_length=200) for a, b in words]
    assert answers == [native_bridge.sc_scc_packed_np(a, b, bit_length=200) for a, b in words]
    assert len(set(answers)) > 30 and all(-1.0 <= value <= 1.0 for value in answers)
