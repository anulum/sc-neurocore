# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tournament selector contract tests

"""Strict contract tests for evolutionary-substrate tournament selection."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.evo_substrate.evo_substrate import Organism, TournamentSelector


def test_tournament_select_rejects_empty_population() -> None:
    """Reject empty tournament populations before RNG sampling."""
    selector = TournamentSelector(tournament_size=3)
    empty_population: list[Organism] = []
    rng = np.random.default_rng(7)

    with pytest.raises(ValueError, match="non-empty population"):
        selector.select(empty_population, rng)


def test_tournament_select_n_propagates_empty_population_rejection() -> None:
    """Reject batched selection from an empty population consistently."""
    selector = TournamentSelector(tournament_size=2)
    empty_population: list[Organism] = []
    rng = np.random.default_rng(11)

    with pytest.raises(ValueError, match="non-empty population"):
        selector.select_n(empty_population, 2, rng)
