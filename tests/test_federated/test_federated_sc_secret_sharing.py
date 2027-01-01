# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSecretSharing from former test_federated_sc.py

"""Focused suite: TestSecretSharing from former test_federated_sc.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.federated.federated_sc import (
    bitstream_probability,
    lfsr_encode,
    SecretShare,
)


class TestSecretSharing:
    """XOR secret sharing of bitstreams."""

    def test_split_and_reconstruct(self) -> None:
        """Three shares reconstruct the original stream."""
        ss = SecretShare(num_parties=3)
        rng = np.random.default_rng(42)
        bs = lfsr_encode(0.5, 0xACE1, 128)
        shares = ss.split(bs, rng)
        assert len(shares) == 3
        reconstructed = SecretShare.reconstruct(shares)
        assert np.array_equal(bs, reconstructed)

    def test_no_share_tells_how_many_ones_the_stream_has(self) -> None:
        """Each share is half ones, and all but the last do not depend on the stream at all."""
        sharing = SecretShare(num_parties=3)
        streams = [lfsr_encode(p, 0xACE1, 4096) for p in (0.05, 0.95)]
        rare, frequent = (sharing.split(s, np.random.default_rng(42)) for s in streams)
        for share in (*rare, *frequent):
            assert bitstream_probability(share) == pytest.approx(0.5, abs=0.04)
        for one, other in zip(rare[:-1], frequent[:-1], strict=True):
            np.testing.assert_array_equal(one, other)

    @pytest.mark.parametrize("parties", [1, 0, -2])
    def test_one_party_is_refused(self, parties: int) -> None:
        """The only share would be the stream itself."""
        with pytest.raises(ValueError, match="num_parties must be at least 2"):
            SecretShare(num_parties=parties)

    def test_verify_reconstruction(self) -> None:
        """The shares verify as reconstructing the stream."""
        ss = SecretShare(num_parties=5)
        rng = np.random.default_rng(42)
        bs = lfsr_encode(0.3, 0xACE1, 64)
        shares = ss.split(bs, rng)
        assert SecretShare.verify_reconstruction(bs, shares)

    def test_two_party(self) -> None:
        """Two shares reconstruct the original stream."""
        ss = SecretShare(num_parties=2)
        rng = np.random.default_rng(42)
        bs = np.array([1, 0, 1, 1, 0], dtype=np.uint8)
        shares = ss.split(bs, rng)
        assert np.array_equal(bs, SecretShare.reconstruct(shares))

    @pytest.mark.parametrize("value", [2, 256, 0.9])
    def test_what_is_no_bit_is_refused(self, value: float) -> None:
        """The shares are random bits, so they could hide nothing else."""
        with pytest.raises(ValueError, match="bitstream must contain only 0/1 bits"):
            SecretShare(num_parties=3).split(np.array([1, value, 0]), np.random.default_rng(1))
