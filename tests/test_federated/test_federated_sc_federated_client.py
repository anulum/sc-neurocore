# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestFederatedClient from former test_federated_sc.py

"""Focused suite: TestFederatedClient from former test_federated_sc.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.federated.federated_sc import (
    CommitmentScheme,
    DPMechanism,
    FederatedClient,
    SCGradientEncoder,
)


class TestFederatedClient:
    """Local training and encoding on a client."""

    def test_local_train(self) -> None:
        """Local training returns one gradient per parameter."""
        enc = SCGradientEncoder(bitstream_length=128, dp=DPMechanism(epsilon=2.0))
        client = FederatedClient(client_id=0, encoder=enc)
        data = np.random.default_rng(42).standard_normal((20, 5))
        labels = np.random.default_rng(42).standard_normal(20)
        grads = client.local_train(data, labels)
        assert len(grads) == 5

    @pytest.mark.parametrize(
        ("features", "label"),
        [((1.0, np.nan), 1.0), ((1.0, 1.0), np.inf), ((1e200, 1.0), 1e200)],
        ids=["not-a-number", "infinite", "one-value-overflows"],
    )
    def test_a_gradient_that_is_not_finite_leaves_the_weights(
        self, features: tuple[float, float], label: float
    ) -> None:
        """Unusable or far too large data are an error, and no weight becomes useless by them."""
        client = FederatedClient(client_id=7, encoder=SCGradientEncoder(bitstream_length=64))
        client.local_train(np.ones((4, 2)), np.zeros(4))
        before = client.local_weights
        with (
            np.errstate(over="ignore"),
            pytest.raises(ValueError, match="the gradient of client 7 is not finite"),
        ):
            client.local_train(np.tile(features, (4, 1)), np.full(4, label))
        assert client.local_weights is before

    def test_encode_gradients(self) -> None:
        """Encoding gives streams, a digest and the gradient range."""
        enc = SCGradientEncoder(bitstream_length=128, dp=DPMechanism(epsilon=2.0))
        client = FederatedClient(client_id=1, encoder=enc)
        grads = np.array([0.1, -0.2, 0.3])
        bitstreams, commitment, g_min, g_max = client.encode_gradients(grads)
        assert len(bitstreams) == 3
        assert len(commitment) == 64
        assert g_min <= g_max

    def test_deterministic_by_client_id(self) -> None:
        """Two clients encode the same gradient differently."""
        enc = SCGradientEncoder(bitstream_length=128, dp=DPMechanism(epsilon=5.0))
        c1 = FederatedClient(client_id=0, encoder=enc)
        c2 = FederatedClient(client_id=1, encoder=enc)
        grads = np.array([0.5])
        bs1, _, _, _ = c1.encode_gradients(grads)
        bs2, _, _, _ = c2.encode_gradients(grads)
        assert not np.array_equal(bs1[0], bs2[0])

    def test_the_commitment_can_be_checked_with_the_nonce_the_client_keeps(self) -> None:
        """Each encoding draws a new nonce, and only the latest opens the latest commitment."""
        encoder = SCGradientEncoder(bitstream_length=128, dp=DPMechanism(epsilon=2.0))
        client = FederatedClient(client_id=3, encoder=encoder)
        assert client.nonce is None
        client.encode_gradients(np.array([0.1, -0.2]))
        earlier = client.nonce
        streams, commitment, _, _ = client.encode_gradients(np.array([0.1, -0.2]))
        sent = np.stack(streams)
        assert earlier is not None and client.nonce is not None
        assert CommitmentScheme.verify(sent, commitment, client.nonce) is True
        assert CommitmentScheme.verify(sent, commitment, earlier) is False
        assert CommitmentScheme.verify(sent, commitment) is False

    def test_the_client_draws_from_the_generator_it_is_given(self) -> None:
        """Equal generators give equal streams, and another one gives others."""
        encoder = SCGradientEncoder(bitstream_length=256, dp=DPMechanism(epsilon=1.0))

        def sent(client: FederatedClient) -> bytes:
            streams, _, _, _ = client.encode_gradients(np.array([0.1, -0.2, 0.3]))
            return np.concatenate(streams).tobytes()

        def of_seed(seed: int) -> bytes:
            return sent(FederatedClient(5, encoder, rng=np.random.default_rng(seed)))

        assert of_seed(1) == of_seed(1)
        assert len({sent(FederatedClient(5, encoder)), of_seed(1), of_seed(2)}) == 3

    def test_without_a_generator_the_number_of_the_client_makes_one(self) -> None:
        """Clients do not share the default: each has the generator of its number from the start."""
        encoder = SCGradientEncoder()
        for number in (0, 5):
            expected = np.random.default_rng(number * 7919 + 1).bit_generator.state
            assert FederatedClient(number, encoder).rng.bit_generator.state == expected
            unused = FederatedClient(number, encoder, rng=np.random.default_rng(42))
            assert unused.rng.bit_generator.state == expected

    def test_a_given_generator_is_kept(self) -> None:
        """A generator of another kind or one that has drawn already is never exchanged."""
        used = np.random.default_rng(42)
        used.random()
        for given in (used, np.random.default_rng(7), np.random.Generator(np.random.MT19937(42))):
            assert FederatedClient(5, SCGradientEncoder(), rng=given).rng is given

    def test_equal_generators_do_not_give_equal_nonces(self) -> None:
        """The nonce says nothing about the noise, although the server receives it."""
        encoder = SCGradientEncoder(bitstream_length=256, dp=DPMechanism(epsilon=1.0))
        twins = [
            FederatedClient(client_id=5, encoder=encoder, rng=np.random.default_rng(1))
            for _ in range(2)
        ]
        updates = [twin.encode_gradients(np.array([0.1, -0.2])) for twin in twins]
        assert np.array_equal(np.stack(updates[0][0]), np.stack(updates[1][0]))
        assert twins[0].nonce != twins[1].nonce
        assert updates[0][1] != updates[1][1]
