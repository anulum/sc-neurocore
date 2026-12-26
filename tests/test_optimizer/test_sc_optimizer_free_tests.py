# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Module-level tests from former test_sc_optimizer.py

"""Module-level tests from former test_sc_optimizer.py."""

from __future__ import annotations

from sc_neurocore.optimizer.sc_optimizer import (
    HardwareBudget,
    LayerProfile,
    SCOptimizer,
)
from tests.engine_requirement import require_engine


def test_is_feasible_rejects_power_over_budget() -> None:
    """A power budget below every candidate gives no report."""
    # LUTs fit comfortably but the power ceiling is below any candidate, so the
    # power branch of the feasibility check rejects the configuration.
    opt = SCOptimizer(HardwareBudget(max_luts=10**9, max_power_mw=1e-9))
    report = opt.optimize([LayerProfile(id="L0", mac_count=100)])
    assert report is None


def test_annealing_python_handles_infeasible_trials() -> None:
    """Python annealing skips infeasible trials and still reports its feasible start."""
    # The LUT ceiling is the price of the smallest design: two LUTs for each of the 50
    # multiplications and five for each of the six address bits of 64 cycles. Every dearer
    # trial overshoots it. A length that the engine does not know keeps the search in Python.
    opt = SCOptimizer(HardwareBudget(max_luts=130, max_power_mw=10**9))
    opt.bitstream_options = [64, 4096]
    report = opt.optimize_annealing([LayerProfile(id="L0", mac_count=50)], max_iter=400, seed=1)
    assert report is not None
    assert report.total_luts == 130
    assert report.config["L0"].bitstream_length == 64


def test_annealing_dispatches_to_rust_backend() -> None:
    """The report has the figures that the installed engine gives for the same arguments."""
    engine = require_engine()
    network = [LayerProfile(id="L0", mac_count=100), LayerProfile(id="L1", mac_count=200)]
    answer = engine.py_opt_sa_search([100, 200], [1.0, 1.0], 9_000, 1e4, 0, seed=42)
    report = SCOptimizer(HardwareBudget(9_000, 1e4)).optimize_annealing(network)
    assert report is not None
    assert [layer.luts_used for layer in report.config.values()] == answer["layer_luts"]
    assert [layer.power_used for layer in report.config.values()] == answer["layer_power"]
    assert [layer.accuracy_score for layer in report.config.values()] == answer["layer_accuracy"]


def test_annealing_rust_frontier_is_sorted_and_deduplicated() -> None:
    """The engine's points come in the order of the search and repeat; the report has neither."""
    engine = require_engine()
    network = [LayerProfile(id="L0", mac_count=100), LayerProfile(id="L1", mac_count=200)]
    raw = engine.py_opt_sa_search([100, 200], [1.0, 1.0], 10**6, 1e4, 0, seed=42)
    best = engine.py_opt_extract_pareto(
        raw["pareto_luts"], raw["pareto_power"], raw["pareto_score"]
    )
    points = list(zip(best["luts"], best["power"], best["score"], strict=True))
    assert best["luts"] != sorted(best["luts"])
    report = SCOptimizer(HardwareBudget(10**6, 1e4)).optimize_annealing(network)
    assert report is not None
    luts = [point[0] for point in report.pareto_frontier]
    assert luts == sorted(luts)
    assert len(set(report.pareto_frontier)) == len(report.pareto_frontier)
    assert set(report.pareto_frontier) == set(points)


def test_annealing_rust_infeasible_returns_none() -> None:
    """The engine finds no design for a device without look-up tables."""
    engine = require_engine()
    assert engine.py_opt_sa_search([100], [1.0], 0, 1e4, 0)["feasible"] is False
    opt = SCOptimizer(HardwareBudget(max_luts=0, max_power_mw=10**4))
    assert opt.optimize_annealing([LayerProfile(id="L0", mac_count=100)]) is None


def test_annealing_rust_without_pareto_points() -> None:
    """A search without a trial has no points, and its report the smallest design."""
    engine = require_engine()
    assert engine.py_opt_sa_search([100], [1.0], 10**6, 1e4, 0, max_iter=0)["pareto_luts"] == []
    opt = SCOptimizer(HardwareBudget(max_luts=10**6, max_power_mw=10**4))
    report = opt.optimize_annealing([LayerProfile(id="L0", mac_count=100)], max_iter=0)
    assert report is not None
    assert report.pareto_frontier == []
    assert report.total_luts == 230
