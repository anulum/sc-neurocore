# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Refusals of the core-engine bridge

"""Requests the core-engine bridge refuses, and answers of a faulty engine it does not accept."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

import pytest
from core_engine_bridge_support import (
    NO_WORDS,
    NULL_HANDLE,
    WORD_TOO_MANY,
    bridge_beside,
    faulty_engine,
)

from sc_neurocore._native import core_engine_bridge


@pytest.mark.parametrize(
    "seed,threshold,bit_length,named",
    [(0, 1, 8, "seed"), (1, 70000, 8, "threshold"), (1, 1, 0, "bit_length")],
)
def test_a_stream_outside_the_contract_is_refused(
    seed: int, threshold: int, bit_length: int, named: str
) -> None:
    """The refusal names the value that no register of 16 bits can take."""
    with pytest.raises(ValueError, match=named):
        core_engine_bridge.lfsr_encode_bits(seed=seed, threshold=threshold, bit_length=bit_length)


def test_a_length_that_the_words_cannot_hold_is_refused() -> None:
    """A length has to be positive and may not go beyond the packed words."""
    with pytest.raises(ValueError, match="bit_length must be positive"):
        core_engine_bridge.sc_scc_packed([1, 1], [1, 1], bit_length=0)
    with pytest.raises(ValueError, match="exceeds packed word capacity"):
        core_engine_bridge.sc_scc_packed([1], [1], bit_length=1000)


@pytest.mark.parametrize(
    "fault,refusal",
    [
        (NULL_HANDLE, "lfsr_create returned a null handle"),
        (WORD_TOO_MANY, "unexpected word count"),
        (NO_WORDS, "null bitstream pointer"),
    ],
    ids=["no-handle", "word-too-many", "no-words"],
)
def test_a_wrong_answer_of_the_engine_is_refused(
    tmp_path: Path,
    compiled_core_engine_path: Path,
    native_bridge: ModuleType,
    fault: str,
    refusal: str,
) -> None:
    """A library with one faulty function is refused where the engine itself answers."""
    request = {"seed": 1, "threshold": 0x8000, "bit_length": 64}
    assert native_bridge.lfsr_encode_packed(**request).size == 1
    library = faulty_engine(tmp_path, compiled_core_engine_path, fault)
    bridge = bridge_beside(tmp_path / "beside_a_faulty_engine", library)
    assert bridge.is_available() is True
    with pytest.raises(RuntimeError, match=refusal):
        bridge.lfsr_encode_packed(**request)
