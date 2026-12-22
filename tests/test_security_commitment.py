# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Contract tests for the commitment to an array

"""An array commitment is opened by the same array only: same type, same shape, same nonce."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from sc_neurocore.federated.federated_sc import CommitmentScheme
from sc_neurocore.security.commitment import array_commitment
from sc_neurocore.security.zkp import ZKPVerifier

STREAM = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1], dtype=np.uint8)


def test_the_digest_covers_the_lengths_the_type_the_shape_and_the_entries() -> None:
    """Another implementation can compute the digest from the layout written out here."""
    layout = b"\0\0\0\0\0\0\0\x02ab" + b"\0\0\0\0\0\0\0\x08|u1(16,)" + bytes(STREAM.tolist())
    assert array_commitment(STREAM, b"ab") == hashlib.sha256(layout).hexdigest()


def test_the_same_bytes_read_as_another_type_have_another_commitment() -> None:
    """Sixteen bytes are sixteen, eight, four or two entries, and only one reading was committed."""
    readings = [STREAM.view(kind) for kind in (np.uint8, np.int8, np.uint16, np.uint32, np.uint64)]
    assert len({array_commitment(reading) for reading in readings}) == len(readings)


def test_the_same_entries_in_another_shape_have_another_commitment() -> None:
    """A matrix cannot be opened as the vector of its entries or as its transposed shape."""
    shapes = [STREAM, STREAM.reshape(4, 4), STREAM.reshape(2, 8), STREAM.reshape(8, 2)]
    assert len({array_commitment(shaped) for shaped in shapes}) == len(shapes)


@pytest.mark.parametrize(
    ("kind", "header"),
    [
        (np.bool_, b"|b1(2,)"),
        (np.float16, b"<f2(2,)"),
        (np.float32, b"<f4(2,)"),
        (np.float64, b"<f8(2,)"),
        (np.complex64, b"<c8(2,)"),
        (np.complex128, b"<c16(2,)"),
    ],
)
def test_truth_values_and_floating_point_entries_can_be_committed(
    kind: type[np.generic], header: bytes
) -> None:
    """Each of these types has its own header in the layout, followed by the entries."""
    entries = np.array([1, 0], dtype=np.dtype(kind).newbyteorder("<"))
    layout = bytes(8) + len(header).to_bytes(8, "big") + header + entries.tobytes()
    assert array_commitment(entries) == hashlib.sha256(layout).hexdigest()


def test_the_layout_in_memory_does_not_matter() -> None:
    """Equal arrays have equal commitments, whether stored by rows, by columns or with gaps."""
    matrix = np.arange(12, dtype=np.int32).reshape(3, 4)
    by_columns = np.asfortranarray(matrix)
    with_gaps = np.repeat(matrix, 2, axis=1)[:, ::2]
    assert array_commitment(by_columns) == array_commitment(matrix)
    assert array_commitment(with_gaps) == array_commitment(matrix)


def test_a_byte_cannot_move_from_the_nonce_into_the_array() -> None:
    """The nonce and the array are kept apart, although their bytes follow each other."""
    whole = array_commitment(STREAM, b"")
    shifted = array_commitment(STREAM[1:], STREAM[:1].tobytes())
    assert shifted != whole
    assert CommitmentScheme.verify(STREAM[1:], whole, STREAM[:1].tobytes()) is False


@pytest.mark.parametrize(
    "entries",
    [
        np.array([None, "spike"], dtype=object),
        np.array(["1", "0"]),
        np.array([(1, 0.5)], dtype=[("neuron", "i4"), ("time", "f8")]),
        np.array([0.5], dtype=np.longdouble),
        np.array([0.5], dtype=np.clongdouble),
    ],
    ids=["objects", "text", "records", "long doubles", "complex long doubles"],
)
def test_an_array_whose_bytes_do_not_fix_its_entries_is_refused(entries: np.ndarray) -> None:
    """Addresses of objects say nothing, and a long double has bytes that belong to no value."""
    with pytest.raises(ValueError, match="cannot commit to an array of element type"):
        array_commitment(entries)


def test_no_value_can_be_revealed_through_another_type() -> None:
    """A verifier refuses the committed bytes under a wider type, whichever value is stated."""
    commitment = ZKPVerifier.commit(STREAM)
    challenge = ZKPVerifier.generate_challenge(commitment)
    opened = STREAM.view(np.uint16)
    stated = {0, 1, int(opened[challenge % opened.size])}
    assert not any(ZKPVerifier.verify(commitment, challenge, bit, opened) for bit in stated)
    assert ZKPVerifier.verify(commitment, challenge, int(STREAM[challenge]), STREAM) is True


def test_a_federated_update_cannot_be_opened_as_another_type() -> None:
    """The aggregation server refuses the committed bytes when their type or nonce differs."""
    nonce = CommitmentScheme.generate_nonce(np.random.default_rng(7))
    commitment = CommitmentScheme.commit(STREAM, nonce)
    assert CommitmentScheme.verify(STREAM, commitment, nonce) is True
    assert CommitmentScheme.verify(STREAM.view(np.uint32), commitment, nonce) is False
    assert CommitmentScheme.verify(STREAM, commitment) is False


def test_both_schemes_give_the_same_commitment_without_a_nonce() -> None:
    """A stream committed for one scheme can be checked by the other."""
    assert CommitmentScheme.commit(STREAM) == ZKPVerifier.commit(STREAM)
    assert CommitmentScheme.commit(STREAM, b"") == CommitmentScheme.commit(STREAM)
