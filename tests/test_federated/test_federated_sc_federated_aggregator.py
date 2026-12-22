# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestFederatedAggregator from former test_federated_sc.py

"""Focused suite: TestFederatedAggregator from former test_federated_sc.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.federated.federated_sc import (
    CommitmentScheme,
    FederatedAggregator,
    bitstream_probability,
    lfsr_encode,
)


class TestFederatedAggregator:
    """Aggregating client bitstreams on the server."""

    def test_majority_vote(self) -> None:
        """Aggregated bits follow the clients' majority."""
        agg = FederatedAggregator(num_clients=3, bitstream_length=8)
        bs1 = [np.array([1, 1, 1, 0, 0, 0, 1, 0], dtype=np.uint8)]
        bs2 = [np.array([1, 1, 0, 0, 0, 1, 1, 0], dtype=np.uint8)]
        bs3 = [np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=np.uint8)]
        result = agg.aggregate_bitstreams([bs1, bs2, bs3])
        assert result[0][0] == 1
        assert result[0][3] == 0

    def test_aggregation_preserves_probability(self) -> None:
        """Aggregating streams of 0.5 stays near 0.5."""
        rng = np.random.default_rng(42)
        agg = FederatedAggregator(num_clients=5, bitstream_length=1024)
        client_bs = []
        for i in range(5):
            bs = lfsr_encode(0.5, 0xACE1 + i * 1000, 1024)
            client_bs.append([bs])
        result = agg.aggregate_bitstreams(client_bs)
        p = bitstream_probability(result[0])
        assert abs(p - 0.5) < 0.1

    def test_weighted_aggregation(self) -> None:
        """A heavily weighted client dominates the result."""
        agg = FederatedAggregator(num_clients=2, bitstream_length=8)
        bs1 = [np.ones(8, dtype=np.uint8)]  # all 1s
        bs2 = [np.zeros(8, dtype=np.uint8)]  # all 0s
        # Heavy weight on client 0
        result = agg.aggregate_bitstreams([bs1, bs2], weights=[0.9, 0.1])
        assert np.sum(result[0]) == 8  # client 0 dominates

    def test_uniform_vs_weighted(self) -> None:
        """Uniform voting gives zeros; a heavy weight gives one client's ones."""
        agg = FederatedAggregator(num_clients=3, bitstream_length=8)
        bs1 = [np.ones(8, dtype=np.uint8)]
        bs2 = [np.zeros(8, dtype=np.uint8)]
        bs3 = [np.zeros(8, dtype=np.uint8)]
        # Uniform: 1 vs 2 → 0 wins
        uniform = agg.aggregate_bitstreams([bs1, bs2, bs3])
        assert np.sum(uniform[0]) == 0
        # Weighted: client 0 gets 0.8 → 1 wins
        weighted = agg.aggregate_bitstreams([bs1, bs2, bs3], weights=[0.8, 0.1, 0.1])
        assert np.sum(weighted[0]) == 8

    def test_outlier_detection_normal(self) -> None:
        """Similar clients raise no outlier."""
        agg = FederatedAggregator(num_clients=3, bitstream_length=128)
        rng = np.random.default_rng(42)
        similar = [
            [lfsr_encode(0.5, 0xACE1, 128)],
            [lfsr_encode(0.5, 0xBEEF, 128)],
            [lfsr_encode(0.5, 0xCAFE, 128)],
        ]
        outliers = agg.detect_outliers(similar, threshold=0.1)
        assert not any(outliers)

    def test_outlier_detection_catches_adversary(self) -> None:
        """An opposing client is flagged as an outlier."""
        agg = FederatedAggregator(num_clients=3, bitstream_length=128)
        normal = lfsr_encode(0.5, 0xACE1, 128)
        adversary = np.ones(128, dtype=np.uint8)
        outliers = agg.detect_outliers(
            [[normal], [normal.copy()], [adversary]],
            threshold=0.9,
        )
        assert outliers[2] is True  # adversary flagged

    def test_single_client_no_outlier(self) -> None:
        """A lone client is never an outlier."""
        agg = FederatedAggregator(num_clients=1)
        outliers = agg.detect_outliers([[np.ones(10, dtype=np.uint8)]])
        assert outliers == [False]

    def test_outlier_detection_zero_norm_client(self) -> None:
        """An all-zero update is flagged as an outlier."""
        # A client whose update is all zeros has zero norm, so its cosine
        # similarity is undefined and defined as 0 rather than dividing by zero;
        # below any positive threshold it is flagged as an outlier.
        agg = FederatedAggregator(num_clients=2, bitstream_length=16)
        empty = [np.zeros(16, dtype=np.uint8)]
        active = [np.ones(16, dtype=np.uint8)]
        outliers = agg.detect_outliers([empty, active], threshold=0.1)
        assert outliers[0] is True

    def test_verify_commitments_matches_and_rejects(self) -> None:
        """A matching commitment verifies and a wrong one fails."""
        agg = FederatedAggregator(num_clients=2, bitstream_length=4)
        bs_a = [np.array([1, 0, 1, 1], dtype=np.uint8)]
        bs_b = [np.array([0, 1, 0, 0], dtype=np.uint8)]
        good = CommitmentScheme.commit(np.stack(bs_a))
        results = agg.verify_commitments([bs_a, bs_b], [good, "deadbeef"])
        assert results == [True, False]

    def test_a_bit_cannot_move_from_one_gradient_to_the_next(self) -> None:
        """The same bits in the same order, divided in another way, are another update."""
        aggregator = FederatedAggregator(num_clients=1, bitstream_length=4)
        bits = np.array([1, 0, 1, 1, 0, 0, 1, 0], dtype=np.uint8)
        commitment = CommitmentScheme.commit(np.stack([bits[:4], bits[4:]]))
        divisions = {
            "as committed": [bits[:4], bits[4:]],
            "one stream": [bits],
            "four streams": [bits[:2], bits[2:4], bits[4:6], bits[6:]],
            "unequal streams": [bits[:3], bits[3:]],
        }
        accepted = {
            name: aggregator.verify_commitments([streams], [commitment])[0]
            for name, streams in divisions.items()
        }
        assert accepted == {
            "as committed": True,
            "one stream": False,
            "four streams": False,
            "unequal streams": False,
        }

    @pytest.mark.parametrize(
        "streams",
        [[], [np.array([None, None], dtype=object)], [np.array(["1", "0"])]],
        ids=["no stream", "objects", "text"],
    )
    def test_an_update_that_cannot_be_committed_to_names_its_client(
        self, streams: list[np.ndarray]
    ) -> None:
        """The check answers for each client, so one unusable update does not hide the others."""
        aggregator = FederatedAggregator(num_clients=2, bitstream_length=2)
        honest = [np.array([1, 0], dtype=np.uint8)]
        commitment = CommitmentScheme.commit(np.stack(honest))
        assert aggregator.verify_commitments([honest, streams], [commitment] * 2) == [True, False]

    @pytest.mark.parametrize(
        ("committed", "nonces"),
        [(1, None), (3, None), (2, []), (2, [b"n"]), (2, [b"n", b"n", b"n"])],
    )
    def test_a_client_without_a_commitment_or_nonce_is_not_skipped(
        self, committed: int, nonces: list[bytes] | None
    ) -> None:
        """Lists of different length are refused instead of being cut to the shortest."""
        aggregator = FederatedAggregator(num_clients=2, bitstream_length=4)
        update = [np.array([1, 0, 1, 1], dtype=np.uint8)]
        commitments = [CommitmentScheme.commit(update[0], b"n")] * committed
        with pytest.raises(ValueError, match="updates, commitments and nonces differ in number"):
            aggregator.verify_commitments([update, update], commitments, nonces)
