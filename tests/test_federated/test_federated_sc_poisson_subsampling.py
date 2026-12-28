# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The draw of the clients of a federated round

"""The draw of clients: every client on its own, and possibly nobody."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.federated.federated_sc import (
    FederatedClient,
    poisson_subsample,
    SCGradientEncoder,
)


class TestPoissonSubsampling:
    """Poisson subsampling of clients."""

    def test_a_draw_can_be_empty(self) -> None:
        """Nobody takes part in place of the drawn; the first client is drawn as often as the last."""
        enc = SCGradientEncoder(bitstream_length=64)
        clients = [FederatedClient(client_id=i, encoder=enc) for i in range(4)]
        rng = np.random.default_rng(42)
        draws = [poisson_subsample(clients, sampling_rate=0.1, rng=rng) for _ in range(4000)]
        empty = sum(not draw for draw in draws)
        assert empty / 4000 == pytest.approx(0.9**4, abs=0.04)
        for client in clients:
            taken = sum(any(drawn is client for drawn in draw) for draw in draws)
            assert taken / 4000 == pytest.approx(0.1, abs=0.03)

    def test_full_rate_selects_all(self) -> None:
        """A rate of 1 selects every client."""
        enc = SCGradientEncoder(bitstream_length=64)
        clients = [FederatedClient(client_id=i, encoder=enc) for i in range(5)]
        rng = np.random.default_rng(42)
        selected = poisson_subsample(clients, sampling_rate=1.0, rng=rng)
        assert len(selected) == 5

    def test_half_rate_reasonable(self) -> None:
        """A rate of 0.5 selects between 20 and 80 of 100."""
        enc = SCGradientEncoder(bitstream_length=64)
        clients = [FederatedClient(client_id=i, encoder=enc) for i in range(100)]
        rng = np.random.default_rng(42)
        selected = poisson_subsample(clients, sampling_rate=0.5, rng=rng)
        assert 20 < len(selected) < 80
