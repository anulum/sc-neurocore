# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestPoissonIsolation from former test_model_poisson.py

"""Focused suite: TestPoissonIsolation from former test_model_poisson.py."""

from __future__ import annotations

from sc_neurocore.neurons.models.poisson import (
    PoissonNeuron,
)


class TestPoissonIsolation:
    """The PoissonNeuron in isolation."""

    def test_construction_defaults(self) -> None:
        """Construction defaults."""
        n = PoissonNeuron()
        assert n.rate_hz == 100.0
        assert n.dt_ms == 1.0

    def test_step_returns_binary(self) -> None:
        """One step returns a binary spike."""
        n = PoissonNeuron()
        assert n.step() in (0, 1)

    def test_rng_initialised(self) -> None:
        """Internal RNG should be initialised after construction."""
        n = PoissonNeuron()
        assert hasattr(n, "_rng")

    def test_reset_replays_the_seeded_event_stream(self) -> None:
        """Reset restores execution state even though no membrane state exists."""
        n = PoissonNeuron(seed=0xACE1)
        first = [n.step() for _ in range(1000)]
        assert n.rng_state != n.initial_seed
        n.reset()
        assert n.rng_state == n.initial_seed == 0xACE1
        assert [n.step() for _ in range(1000)] == first

    def test_default_seed_is_reproducible_and_none_requests_entropy(self) -> None:
        """Omitted seeds replay; explicit ``None`` constructs independent streams.

        Eight streams with the same of 65,535 seeds are no chance but a constant.
        """
        default_a = PoissonNeuron(rate_hz=200.0)
        default_b = PoissonNeuron(rate_hz=200.0)
        assert [default_a.step() for _ in range(1000)] == [default_b.step() for _ in range(1000)]

        seeds = {PoissonNeuron(rate_hz=200.0, seed=None).initial_seed for _ in range(8)}
        assert len(seeds) > 1
        assert all(1 <= seed <= 65_535 for seed in seeds)
