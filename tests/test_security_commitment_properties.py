# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Properties of the commitment to an array

"""What holds for the commitment to every array: only the same type, shape, bytes and nonce open it."""

from __future__ import annotations

from typing import Any

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from sc_neurocore.security.commitment import array_commitment
from sc_neurocore.security.zkp import ZKPVerifier

Array = np.ndarray[Any, Any]

KINDS = st.one_of(
    hnp.boolean_dtypes(),
    hnp.integer_dtypes(),
    hnp.unsigned_integer_dtypes(),
    hnp.floating_dtypes(sizes=(16, 32, 64)),
    hnp.complex_number_dtypes(sizes=(64, 128)),
)
ARRAYS = hnp.arrays(
    dtype=KINDS, shape=hnp.array_shapes(min_dims=0, max_dims=3, min_side=0, max_side=6)
)
NONCES = st.binary(max_size=9)


@st.composite
def neighbours(draw: st.DrawFn) -> tuple[Array, Array]:
    """Draw an array and a copy of it, the same bytes seen differently, or another array."""
    array = draw(ARRAYS)
    others = [array.copy(), array.reshape(-1), array.reshape(1, *array.shape), draw(ARRAYS)]
    if array.size:
        changed = bytearray(array.tobytes())
        changed[draw(st.integers(0, len(changed) - 1))] ^= 1
        if array.dtype.kind != "b":
            others.append(np.frombuffer(bytes(changed), dtype=array.dtype).reshape(array.shape))
        others.append(np.frombuffer(array.tobytes(), dtype=np.uint8))
    return array, draw(st.sampled_from(others))


@settings(max_examples=300, deadline=None)
@given(neighbours(), NONCES, NONCES)
def test_two_commitments_are_equal_exactly_when_everything_committed_to_is(
    pair: tuple[Array, Array], nonce: bytes, other_nonce: bytes
) -> None:
    """Type, shape, bytes and nonce decide, and nothing else does."""
    first, second = pair
    same = (
        first.dtype == second.dtype
        and first.shape == second.shape
        and first.tobytes() == second.tobytes()
    )
    assert (array_commitment(first, nonce) == array_commitment(second, nonce)) is same
    assert (array_commitment(first, nonce) == array_commitment(first, other_nonce)) is (
        nonce == other_nonce
    )


@settings(max_examples=200, deadline=None)
@given(ARRAYS, NONCES)
def test_the_order_in_memory_never_matters(array: Array, nonce: bytes) -> None:
    """The entries are hashed by rows, however they are stored."""
    by_columns = array.copy(order="F")
    assert array_commitment(by_columns, nonce) == array_commitment(array.copy(order="C"), nonce)


@settings(max_examples=200, deadline=None)
@given(ARRAYS)
def test_an_honest_opening_is_accepted_unless_its_value_is_not_a_number(array: Array) -> None:
    """The stated value has to equal the committed one, and NaN equals nothing."""
    commitment = ZKPVerifier.commit(array)
    challenge = ZKPVerifier.generate_challenge(commitment)
    if array.size == 0:
        assert ZKPVerifier.verify(commitment, challenge, 0, array) is False
        return
    value = array.flat[challenge % array.size]
    accepted = ZKPVerifier.verify(commitment, challenge, value, array)
    assert accepted is bool(value == value)


@settings(max_examples=200, deadline=None)
@given(st.text(max_size=70), ARRAYS)
def test_a_text_that_is_no_commitment_is_refused_without_an_error(text: str, array: Array) -> None:
    """Whatever a sender writes in the place of a commitment, the answer is no."""
    assert ZKPVerifier.verify(text, 0, 0, array) is False
