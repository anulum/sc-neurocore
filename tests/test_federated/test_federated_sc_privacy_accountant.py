# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestPrivacyAccountant from former test_federated_sc.py

"""Focused suite: TestPrivacyAccountant from former test_federated_sc.py."""

from __future__ import annotations

from itertools import product
from math import inf, log, prod

import pytest
from sc_neurocore.federated.federated_sc import (
    DPMechanism,
    PrivacyAccountant,
)


class TestPrivacyAccountant:
    """Accounting the privacy budget over rounds."""

    def test_initial_state(self) -> None:
        """A new accountant has spent nothing."""
        acc = PrivacyAccountant(target_epsilon=10.0)
        assert acc.current_epsilon() == 0.0
        assert not acc.is_exhausted()
        assert acc.rounds_consumed == 0

    def test_consume_round(self) -> None:
        """A consumed round is counted and spends epsilon."""
        acc = PrivacyAccountant(target_epsilon=100.0)
        dp = DPMechanism(epsilon=1.0)
        result = acc.consume_round(mechanism=dp, bitstream_length=64)
        assert result is True
        assert acc.rounds_consumed == 1
        assert acc.current_epsilon() > 0

    def test_budget_exhaustion(self) -> None:
        """Enough rounds exhaust the budget."""
        acc = PrivacyAccountant(target_epsilon=0.01, target_delta=1e-5)
        dp = DPMechanism(epsilon=1.0)
        for _ in range(100):
            acc.consume_round(dp, 256)
        assert acc.is_exhausted()

    def test_remaining_epsilon(self) -> None:
        """The remaining epsilon falls from the full budget."""
        acc = PrivacyAccountant(target_epsilon=100.0)
        assert acc.remaining_epsilon() == 100.0
        dp = DPMechanism(epsilon=1.0)
        acc.consume_round(dp, 64)
        assert acc.remaining_epsilon() < 100.0

    @pytest.mark.parametrize("alpha", [1.5, 2.0, 8.0])
    @pytest.mark.parametrize("epsilon", [0.1, 1.0, 5.0, 10.0])
    def test_the_cost_is_the_divergence_of_the_released_streams(
        self, epsilon: float, alpha: float
    ) -> None:
        """The cost equals the definition, summed over every output of the two most distant streams."""
        dp = DPMechanism(epsilon=epsilon)
        flipped, kept = dp.flip_probability, 1 - dp.flip_probability
        moment = 0.0
        for output in product((0, 1), repeat=4):
            from_ones = prod(kept if bit else flipped for bit in output)
            from_zeros = prod(flipped if bit else kept for bit in output)
            moment += from_ones**alpha * from_zeros ** (1 - alpha)
        acc = PrivacyAccountant(alpha=alpha)
        acc.consume_round(dp, 4)
        assert acc.rdp_budget == pytest.approx(log(moment) / (alpha - 1), rel=1e-9)

    def test_less_noise_costs_more(self) -> None:
        """The cost rises with epsilon from 0 for a coin toss to infinity without any noise."""
        costs = []
        for epsilon in (0.0, 0.1, 1.0, 5.0, 10.0):
            acc = PrivacyAccountant()
            acc.consume_round(DPMechanism(epsilon=epsilon), 256)
            costs.append(acc.rdp_budget)
        assert costs[0] == pytest.approx(0.0, abs=1e-12)
        assert costs == sorted(costs) and len(set(costs)) == len(costs)
        certain = PrivacyAccountant(target_epsilon=1e300)
        assert certain.consume_round(DPMechanism(epsilon=-800.0), 1) is False
        assert certain.current_epsilon() == inf
