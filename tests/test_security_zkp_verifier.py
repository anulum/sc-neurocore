# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the bitstream commitment and its opening

"""A bitstream commitment, the challenge that follows from it and the check of its opening."""

from __future__ import annotations

import numpy as np

from sc_neurocore.security.zkp import ZKPVerifier


class TestZKPVerifier:
    """The commitment to a bitstream, its challenge and the check of its opening."""

    def test_commit_generates_hash(self) -> None:
        """Commitment should generate a valid SHA256 hash."""
        bitstream = np.array([1, 0, 1, 1, 0, 1, 0, 0], dtype=np.uint8)
        commitment = ZKPVerifier.commit(bitstream)

        assert isinstance(commitment, str)
        assert len(commitment) == 64  # SHA256 hex digest length
        assert all(c in "0123456789abcdef" for c in commitment)

    def test_commit_deterministic(self) -> None:
        """Same input should produce same commitment."""
        bitstream = np.array([1, 0, 1, 1], dtype=np.uint8)
        c1 = ZKPVerifier.commit(bitstream)
        c2 = ZKPVerifier.commit(bitstream)

        assert c1 == c2

    def test_commit_different_inputs_different_hashes(self) -> None:
        """Different inputs should produce different commitments."""
        bs1 = np.array([1, 0, 1, 1], dtype=np.uint8)
        bs2 = np.array([1, 0, 1, 0], dtype=np.uint8)

        c1 = ZKPVerifier.commit(bs1)
        c2 = ZKPVerifier.commit(bs2)

        assert c1 != c2

    def test_generate_challenge_deterministic(self) -> None:
        """Challenge should be deterministic based on commitment."""
        commitment = "abc123def456abc123def456abc123def456abc123def456abc123def456abcd"
        ch1 = ZKPVerifier.generate_challenge(commitment)
        ch2 = ZKPVerifier.generate_challenge(commitment)

        assert ch1 == ch2

    def test_the_first_eight_digits_select_one_of_ten_positions(self) -> None:
        """The challenge is the last decimal digit of the number they form."""
        for number in (0, 7, 9, 10, 19, 4_294_967_295):
            commitment = f"{number:08x}" + "f" * 56
            assert ZKPVerifier.generate_challenge(commitment) == int(str(number)[-1])

    def test_a_stream_shorter_than_the_challenge_range_can_be_opened(self) -> None:
        """The challenge counts on from the start of a stream with fewer than ten entries."""
        bitstream = np.array([1, 0, 1, 1, 0, 1, 0, 0], dtype=np.uint8)
        commitment = ZKPVerifier.commit(bitstream)
        challenge = ZKPVerifier.generate_challenge(commitment)

        result = ZKPVerifier.verify(
            commitment=commitment,
            challenge_idx=challenge,
            revealed_bit=int(bitstream[challenge % len(bitstream)]),
            bitstream_slice=bitstream,
        )

        assert result is True

    def test_the_whole_protocol_accepts_an_honest_opening(self) -> None:
        """Commit, derive the challenge, open the stream and have it accepted."""
        # Prover has a bitstream
        prover_bitstream = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 1], dtype=np.uint8)

        # Step 1: Prover commits
        commitment = ZKPVerifier.commit(prover_bitstream)

        # Step 2: Verifier generates challenge
        challenge_idx = ZKPVerifier.generate_challenge(commitment)

        # Step 3: Prover reveals bit at challenge index
        revealed_bit = int(prover_bitstream[challenge_idx])

        # Step 4: Verifier checks
        is_valid = ZKPVerifier.verify(
            commitment=commitment,
            challenge_idx=challenge_idx,
            revealed_bit=revealed_bit,
            bitstream_slice=prover_bitstream,
        )

        assert is_valid is True

    def test_an_opening_that_differs_in_one_entry_is_refused(self) -> None:
        """No stream but the committed one is accepted, whichever entry was changed."""
        stream = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 1], dtype=np.uint8)
        commitment = ZKPVerifier.commit(stream)
        challenge = ZKPVerifier.generate_challenge(commitment)
        for position in range(stream.size):
            forged = stream.copy()
            forged[position] ^= 1
            assert (
                ZKPVerifier.verify(commitment, challenge, int(forged[challenge]), forged) is False
            )
        shorter, longer = stream[:-1], np.append(stream, np.uint8(0))
        assert ZKPVerifier.verify(commitment, challenge, int(stream[challenge]), longer) is False
        assert ZKPVerifier.verify(commitment, challenge, 1, shorter) is False
        wider = stream.astype(np.int64)
        assert ZKPVerifier.verify(commitment, challenge, int(stream[challenge]), wider) is False

    def test_a_false_bit_or_another_challenge_is_refused(self) -> None:
        """The committed stream alone is not enough: the challenge and the stated bit must fit."""
        stream = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 1], dtype=np.uint8)
        commitment = ZKPVerifier.commit(stream)
        challenge = ZKPVerifier.generate_challenge(commitment)
        bit = int(stream[challenge])
        assert ZKPVerifier.verify(commitment, challenge, 1 - bit, stream) is False
        for other in set(range(-1, 12)) - {challenge}:
            stated = int(stream[other % stream.size])
            assert ZKPVerifier.verify(commitment, other, stated, stream) is False

    def test_an_empty_stream_or_a_text_that_is_no_commitment_is_refused(self) -> None:
        """An empty stream has no entry to reveal, and other text is refused without an error."""
        empty = np.array([], dtype=np.uint8)
        commitment = ZKPVerifier.commit(empty)
        challenge = ZKPVerifier.generate_challenge(commitment)
        assert ZKPVerifier.verify(commitment, challenge, 0, empty) is False
        for text in ("", "not a digest", "záväzok", "\ud800"):
            assert ZKPVerifier.verify(text, 0, 1, np.array([1], dtype=np.uint8)) is False
