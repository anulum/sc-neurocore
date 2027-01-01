# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hash commitment to a spike bitstream and the check of its opening

"""Commit to a spike bitstream and check the stream that is later opened against it.

The commitment is a SHA-256 digest that covers the stream, its data type and its shape. Whoever holds
only the digest cannot be handed another stream afterwards, because the opened one must have the same
digest. The opening hands over
the whole stream, so the check is **not** zero-knowledge, and a digest of a short or guessable
stream can be found by trying all candidates.
"""

import hmac
from typing import Any

import numpy as np

from sc_neurocore.security.commitment import array_commitment

#: Number of positions a challenge can ask for.
_CHALLENGE_POSITIONS = 10


class ZKPVerifier:
    """Commit to a spike bitstream, derive a challenge from it and check its opening.

    The name is kept for existing callers. The protocol is a hash commitment with a full opening and
    not a zero-knowledge proof: the verifier sees the stream.
    """

    @staticmethod
    def commit(bitstream: np.ndarray[Any, Any]) -> str:
        """Return the commitment to a bitstream.

        Parameters
        ----------
        bitstream : np.ndarray[Any, Any]
            The stream. The same bits in another data type or shape have another commitment.

        Returns
        -------
        str
            The SHA-256 digest in hexadecimal.

        Raises
        ------
        ValueError
            If the entries are neither numbers nor truth values.
        """
        return array_commitment(bitstream)

    @staticmethod
    def generate_challenge(commitment: str) -> int:
        """Return the position the commitment itself asks for.

        Parameters
        ----------
        commitment : str
            A commitment made by :meth:`commit`.

        Returns
        -------
        int
            A position from 0 to 9. It follows from the commitment, so neither side can choose it.
        """
        return int(commitment[:8], 16) % _CHALLENGE_POSITIONS

    @staticmethod
    def verify(
        commitment: str,
        challenge_idx: int,
        revealed_bit: int,
        bitstream_slice: np.ndarray[Any, Any],
    ) -> bool:
        """Check an opened bitstream against its commitment, its challenge and the revealed bit.

        Parameters
        ----------
        commitment : str
            The commitment received before the stream was opened.
        challenge_idx : int
            The position asked for; it must be the one :meth:`generate_challenge` derives.
        revealed_bit : int
            The value the prover states for that position. In a stream with fewer than ten entries
            the position counts on from the start.
        bitstream_slice : np.ndarray[Any, Any]
            The opened stream, complete and in the data type and shape it was committed in.

        Returns
        -------
        bool
            ``True`` only when the stream has this commitment, the challenge belongs to it and the
            stream holds the revealed value at that position.

        Raises
        ------
        ValueError
            If the entries of the opened stream are neither numbers nor truth values.
        """
        opened = ZKPVerifier.commit(bitstream_slice)
        # A text received as JSON can hold half a surrogate pair, which has no UTF-8 form.
        if not hmac.compare_digest(opened.encode(), commitment.encode(errors="surrogatepass")):
            return False
        if bitstream_slice.size == 0 or challenge_idx != ZKPVerifier.generate_challenge(commitment):
            return False
        return bool(bitstream_slice.flat[challenge_idx % bitstream_slice.size] == revealed_bit)
