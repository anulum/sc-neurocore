# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestDPMechanism from former test_federated_sc.py

"""Focused suite: TestDPMechanism from former test_federated_sc.py."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import binom
from sc_neurocore.federated.federated_sc import (
    DPMechanism,
    lfsr_encode,
)


class TestDPMechanism:
    """Randomised response on bitstreams."""

    def test_flip_probability_range(self) -> None:
        """The flip probability lies strictly between 0 and 0.5."""
        dp = DPMechanism(epsilon=1.0)
        p = dp.flip_probability
        assert 0.0 < p < 0.5

    def test_higher_epsilon_less_noise(self) -> None:
        """A higher epsilon flips fewer bits."""
        dp_low = DPMechanism(epsilon=0.5)
        dp_high = DPMechanism(epsilon=5.0)
        assert dp_high.flip_probability < dp_low.flip_probability

    def test_privatise_preserves_length(self) -> None:
        """Privatising keeps the bitstream length."""
        dp = DPMechanism(epsilon=1.0)
        rng = np.random.default_rng(42)
        bs = lfsr_encode(0.5, 0xACE1, 256)
        noisy = dp.privatise(bs, rng)
        assert len(noisy) == len(bs)

    def test_privatise_changes_bits(self) -> None:
        """Privatising flips at least one bit."""
        dp = DPMechanism(epsilon=0.1)
        rng = np.random.default_rng(42)
        bs = lfsr_encode(0.5, 0xACE1, 1000)
        noisy = dp.privatise(bs, rng)
        diff = np.sum(bs != noisy)
        assert diff > 0

    def test_high_epsilon_preserves_most_bits(self) -> None:
        """A high epsilon flips fewer than 100 of 1000 bits."""
        dp = DPMechanism(epsilon=10.0)
        rng = np.random.default_rng(42)
        bs = lfsr_encode(0.5, 0xACE1, 1000)
        noisy = dp.privatise(bs, rng)
        diff = np.sum(bs != noisy)
        assert diff < 100

    def test_per_bit_epsilon(self) -> None:
        """The per-bit epsilon is positive."""
        dp = DPMechanism(epsilon=2.0)
        assert dp.per_bit_epsilon() > 0

    def test_per_bit_epsilon_degenerate_flip_probability_is_infinite(self) -> None:
        """A flip probability of 1 or more gives an infinite epsilon."""
        # A deeply negative epsilon drives the flip probability to 1.0 (every
        # bit flipped), where ln((1-p)/p) is undefined: the per-bit cost is
        # reported as infinite rather than raising.
        dp = DPMechanism(epsilon=-800.0)
        assert dp.flip_probability >= 1.0
        assert dp.per_bit_epsilon() == float("inf")

    def test_total_epsilon(self) -> None:
        """The total epsilon over a stream is positive."""
        dp = DPMechanism(epsilon=1.0)
        total = dp.total_epsilon(256)
        assert total > 0

    @pytest.mark.parametrize("epsilon", [0.01, 0.1, 0.5, 1.0, 3.0])
    @pytest.mark.parametrize("length", [1, 256, 4096])
    def test_total_epsilon_bounds_the_loss_of_the_stream(self, epsilon: float, length: int) -> None:
        """Beyond the stated epsilon lies at most delta, computed exactly from the binomial law."""
        dp = DPMechanism(epsilon=epsilon)
        delta = 1e-5
        total = dp.total_epsilon(length, delta)
        kept = np.arange(length + 1)
        log_ratio = (2 * kept - length) * dp.per_bit_epsilon()
        weight = binom.pmf(kept, length, 1 - dp.flip_probability)
        beyond = log_ratio > total
        excess = float(np.sum(weight[beyond] * -np.expm1(total - log_ratio[beyond])))
        assert excess <= delta
        assert total <= length * dp.per_bit_epsilon()

    def test_total_epsilon_is_infinite_without_noise(self) -> None:
        """A stream sent as it is has no finite epsilon."""
        assert DPMechanism(epsilon=-800.0).total_epsilon(1) == float("inf")
