# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SC scope analysis edge tests

"""Contracts for live analyser windows and layer error budgets."""

from __future__ import annotations

import pytest

from sc_neurocore.debug.sc_scope import (
    LayerErrorBudget,
    LiveAnalyzer,
)
from tests.test_debug.sc_scope_edges_support import _sample


def test_live_analyzer_creates_window_for_unknown_layer() -> None:
    """Ingesting samples of an unregistered layer creates a window of the given length."""
    analyzer = LiveAnalyzer(num_layers=1, window_size=3)

    for _ in range(5):
        analyzer.ingest(_sample(layer_id=5))

    assert analyzer.layer_stats(5)["sample_count"] == 3
    assert analyzer.total_samples == 5


def test_layer_error_budget_reports_defaults_when_empty() -> None:
    """An error budget with no history reports zero error and a perfect pass rate."""
    budget = LayerErrorBudget(layer_id=0, expected_density=0.5)

    assert budget.current_error == 0.0
    assert budget.mean_error == 0.0
    assert budget.max_error == 0.0
    assert budget.pass_rate == 1.0


def test_layer_error_budget_tracks_history() -> None:
    """After recording densities the budget reports current, mean and max error."""
    budget = LayerErrorBudget(layer_id=0, expected_density=0.5, tolerance=0.05)

    assert budget.check(0.52) is True
    assert budget.check(0.70) is False

    assert budget.current_error == pytest.approx(0.20)
    assert budget.mean_error == pytest.approx(0.11)
    assert budget.max_error == pytest.approx(0.20)
    assert budget.pass_rate == pytest.approx(0.5)
