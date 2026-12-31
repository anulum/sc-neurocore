# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio precision feasibility checks

"""Test the public tuner against an independent enumeration of the legal assignments."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sc_neurocore.compiler import auto_tune_synapse_precisions


@pytest.mark.parametrize("percent", [3, 4, 5, 6, 7, 8, 9, 10])
def test_feasible_target_uses_lowest_cost_plan(percent: int) -> None:
    """The chosen row attains the target and minimises the advertised cost."""
    plans = []
    for width in range(4, 17):
        for exponent in range(5, 13):
            length = 2**exponent
            error = 0.5 / (2**width - 1) + math.sqrt(math.log(40.0) / (2 * length))
            if error <= percent / 100:
                plans.append((width * exponent, error, width, length))
    cost, error, width, length = min(plans)
    manifest = auto_tune_synapse_precisions([np.array([1.0])], target_error_percent=percent)
    (row,) = manifest["assignments"]
    assert (row["bit_width"], row["bitstream_length"]) == (width, length)
    assert row["total_error_bound"] == pytest.approx(error)
    assert manifest["api_surface"]["estimated_lut_cost"] == cost


@pytest.mark.parametrize("percent", [1, 2])
def test_unattainable_target_reports_the_nearest_bound(percent: int) -> None:
    """The maximum width and stream length set a floor above both targets."""
    with pytest.raises(ValueError, match="achievable"):
        auto_tune_synapse_precisions([np.array([1.0])], target_error_percent=percent)


def test_strict_assignment_uses_local_budget_and_reports_network_floor() -> None:
    """For multiple layers report the worst nearest row bound in aggregate units."""
    from sc_neurocore.compiler import assign_synapse_precisions
    from sc_neurocore.compiler.precision_search import PrecisionTargetUnreachable

    weights = [np.array([0.1]), np.array([0.6])]
    maps = [np.array([0.25]), np.array([0.8])]
    with pytest.raises(PrecisionTargetUnreachable) as caught:
        assign_synapse_precisions(
            weights,
            sensitivity_maps=maps,
            target_error=0.001,
            require_feasible=True,
            max_bits=6,
            max_length=3000,
        )
    bound = 0.8 * (0.5 / 63 + math.sqrt(math.log(40.0) / 6000))
    assert caught.value.nearest == pytest.approx(bound * math.sqrt(2))


def test_exact_boundary_and_zero_sensitivity() -> None:
    """An exact boundary is accepted and a zero weight takes the smallest plan."""
    from sc_neurocore.compiler import assign_synapse_precisions

    bound = 0.5 / 15 + math.sqrt(-math.log((1 - 0.95) / 2) / 256)
    (row,) = assign_synapse_precisions(
        [np.array([1.0])],
        target_error=bound,
        min_bits=4,
        max_bits=4,
        min_length=128,
        max_length=128,
        require_feasible=True,
    )
    assert row.total_error_bound == pytest.approx(bound)
    (row,) = assign_synapse_precisions(
        [np.array([0.0])],
        min_length=37,
        max_length=100,
        require_feasible=True,
    )
    assert (row.bit_width, row.bitstream_length, row.total_error_bound) == (4, 37, 0.0)


def test_precision_tuning_requires_a_subject() -> None:
    """A zero-layer input cannot claim to have tuned a plan."""
    with pytest.raises(ValueError, match="at least one layer"):
        auto_tune_synapse_precisions([])


def test_best_effort_assignments_remain_available_to_existing_callers() -> None:
    """Non-tuning callers can inspect a capped assignment."""
    from sc_neurocore.compiler.adaptive_precision import (
        assign_synapse_precisions,
    )

    with pytest.warns(RuntimeWarning, match="is too short for the epsilon"):
        (row,) = assign_synapse_precisions(
            [np.array([1.0])], min_bits=2, max_bits=3, target_error=0.0001
        )
    assert row.bit_width == 3
    assert row.total_error_bound > 0.0001


def test_equal_cost_prefers_the_lower_error_bound() -> None:
    """Two feasible configurations cost 36 units and differ in their error bounds."""
    plan = auto_tune_synapse_precisions(
        [np.array([1.0])],
        target_error_percent=9.34,
        min_bits=1,
        max_bits=4,
        min_length=2,
        max_length=16384,
    )
    (row,) = plan["assignments"]
    assert plan["api_surface"]["estimated_lut_cost"] == 36
    assert (row["bit_width"], row["bitstream_length"]) == (3, 4096)
    assert row["total_error_bound"] < 0.5 / 15 + math.sqrt(math.log(40.0) / 1024)


def test_equal_cost_can_favour_the_wider_word() -> None:
    """At cost 60 a five-bit word is more accurate than a four-bit word with a longer stream."""
    plan = auto_tune_synapse_precisions(
        [np.array([1.0])], target_error_percent=4.09, min_bits=4, max_bits=5, max_length=32768
    )
    (row,) = plan["assignments"]
    assert plan["api_surface"]["estimated_lut_cost"] == 60
    assert (row["bit_width"], row["bitstream_length"]) == (5, 4096)
    other_bound = 0.5 / 15 + math.sqrt(math.log(40.0) / (2 * 32768))
    assert row["total_error_bound"] < other_bound <= 0.0409


def test_non_power_of_two_stream_cap_is_the_only_feasible_length() -> None:
    """A stream of length one thousand fits a target that the last power of two misses."""
    plan = auto_tune_synapse_precisions(
        [np.array([1.0])], target_error_percent=5, min_bits=8, max_bits=8, max_length=1000
    )
    (row,) = plan["assignments"]
    assert (row["bit_width"], row["bitstream_length"]) == (8, 1000)
    assert row["total_error_bound"] <= 0.05 < 0.5 / 255 + math.sqrt(math.log(40.0) / 1024)
