# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio display projection and raw custody block

"""Bounded display projection and raw block of ``sc_neurocore.studio.trace_projection``.

The projection must never exceed its point budget, must keep the first and the
last sample and every bucket extremum of every series, and every display point
must map to a raw step. The raw block must state its budget verdict instead of
shortening anything.

The projection's guard against an empty bucket carries an owner-licensed pragma: no
budget can make one, and a sweep of every small budget holds the bound that rules it out.
"""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.studio.state_layout import (
    DeclaredState,
    ObservedState,
    StateLayout,
)
from sc_neurocore.studio.trace_projection import (
    DISPLAY_SCHEMA_VERSION,
    MAX_PLOT_POINTS,
    RAW_SCHEMA_VERSION,
    custody_payload,
    display_sample_indices,
    full_state_trace,
    full_state_traces,
    raw_block,
    sample_times,
)


def _layout(*names: str) -> StateLayout:
    """Declare one observed per-step scalar state for each name."""
    variables = tuple(
        ObservedState(
            DeclaredState(name, "unassigned", "", "", None), "scalar", (), True, "", "per-step"
        )
        for name in names
    )
    return StateLayout(source="descriptor", schema_profile="", variables=variables)


class TestDisplaySampleIndices:
    """Bounded display projections keep endpoints and every bucket extremum."""

    def test_identity_below_the_budget(self) -> None:
        """Return every step unchanged when the trace fits its budget."""
        projection = display_sample_indices(MAX_PLOT_POINTS, [np.zeros(MAX_PLOT_POINTS)])
        assert projection.method == "identity"
        assert projection.point_count == MAX_PLOT_POINTS
        assert projection.sample_index.tolist() == list(range(MAX_PLOT_POINTS))

    @pytest.mark.parametrize("n_steps", [MAX_PLOT_POINTS + 1, 9_999, 100_000])
    @pytest.mark.parametrize("n_series", [1, 4, 14])
    def test_bound_first_last_and_extrema(self, n_steps: int, n_series: int) -> None:
        """Keep the first and last step and each series' extrema within the bound."""
        rng = np.random.default_rng(n_steps + n_series)
        series = [rng.standard_normal(n_steps) for _ in range(n_series)]
        projection = display_sample_indices(n_steps, series)
        index = projection.sample_index
        assert projection.method == "bucket-extrema"
        assert projection.point_count <= MAX_PLOT_POINTS
        assert index[0] == 0 and index[-1] == n_steps - 1
        assert np.all(np.diff(index) > 0)
        for values in series:
            assert float(values[index].max()) == float(values.max())
            assert float(values[index].min()) == float(values.min())

    def test_isolated_spike_survives_reduction(self) -> None:
        """Keep a one-step spike and its undershoot through a large reduction."""
        n_steps = 40_000
        v = np.full(n_steps, -65.0)
        v[31_337] = 30.0
        v[31_338] = -75.0
        projection = display_sample_indices(n_steps, [v])
        shown = set(projection.sample_index.tolist())
        assert {31_337, 31_338} <= shown

    def test_unused_budget_is_spent_on_even_samples(self) -> None:
        """Spend the budget left after the extrema on evenly spaced samples."""
        n_steps = 20_000
        projection = display_sample_indices(n_steps, [np.zeros(n_steps)])
        index = projection.sample_index
        assert projection.point_count <= MAX_PLOT_POINTS
        assert projection.point_count > projection.bucket_count
        assert int(np.max(np.diff(index))) <= 2 * (n_steps // MAX_PLOT_POINTS) + 1

    def test_invalid_inputs_are_rejected(self) -> None:
        """Refuse a non-positive length, a budget below two and a mismatched series."""
        with pytest.raises(ValueError, match="n_steps"):
            display_sample_indices(0, [])
        with pytest.raises(ValueError, match="max_points"):
            display_sample_indices(10, [np.zeros(10)], max_points=1)
        with pytest.raises(ValueError, match="does not match"):
            display_sample_indices(10, [np.zeros(9)])

    def test_budget_cannot_silently_drop_required_extrema(self) -> None:
        """Refuse a budget too small for the endpoints and every series' extrema."""
        values = np.array([0.0, 2.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        with pytest.raises(ValueError, match="preserve endpoints"):
            display_sample_indices(8, [values], max_points=2)
        projection = display_sample_indices(8, [values], max_points=4)
        assert projection.sample_index.tolist() == [0, 1, 2, 7]

    @pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
    def test_nonfinite_samples_are_not_displayed_as_valid_extrema(self, invalid: float) -> None:
        """Refuse a series holding NaN or an infinity instead of showing it as an extremum."""
        with pytest.raises(ValueError, match="finite"):
            display_sample_indices(3, [np.array([1.0, invalid, 2.0])])

    @pytest.mark.parametrize("n_series", [0, 1, 2, 3])
    def test_no_budget_leaves_a_bucket_empty(self, n_series: int) -> None:
        """Split every reduced trace into fewer than half as many buckets as steps.

        The bucket count is 1 or at most ``(max_points - 2) / 2``, and a trace is reduced
        only when it is longer than ``max_points``, so twice the bucket count stays below
        the step count. The integer bucket edges then strictly increase and no bucket is
        empty, which is the named invariant of the projection's licensed empty-bucket
        guard. The sweep covers every budget up to 64 points, each with traces up to 64
        steps longer than it.
        """
        for max_points in range(2 + 2 * n_series, 65):
            for n_steps in range(max_points + 1, max_points + 65):
                steps = np.arange(n_steps, dtype=np.float64)
                series = [np.sin(steps * (k + 1)) for k in range(n_series)]
                projection = display_sample_indices(n_steps, series, max_points=max_points)
                buckets = projection.bucket_count
                assert projection.method == "bucket-extrema"
                assert buckets >= 1 and 2 * buckets < n_steps
                edges = np.linspace(0, n_steps, buckets + 1).astype(np.int64)
                assert bool(np.all(np.diff(edges) > 0))


class TestClockAndRawBlock:
    """Post-step sample times and the raw block's budget verdict."""

    def test_sample_times_are_post_step(self) -> None:
        """Time each sample at the end of its step."""
        assert sample_times(3, 0.5).tolist() == [0.5, 1.0, 1.5]

    def test_raw_block_within_budget_carries_every_step(self) -> None:
        """Carry every step of every trace when the raw block fits its budget."""
        block = raw_block(
            dt=0.5,
            n_steps=3,
            scalar_traces={"v": np.array([1.0, 2.0, 3.0])},
            vector_traces={"u": np.zeros((3, 2))},
            vector_omitted=["big"],
            drive=np.array([0.0, 1.0, 0.0]),
            spikes=[1],
        )
        assert block["schema_version"] == RAW_SCHEMA_VERSION
        assert block["included"] is True
        assert block["element_count"] == 3 * 2 + 6
        assert block["states"] == {"v": [1.0, 2.0, 3.0]}
        assert block["vector_states"] == {"u": [[0.0, 0.0]] * 3}
        assert block["drive"] == [0.0, 1.0, 0.0]
        assert block["spike_indices"] == [1]
        assert block["spike_times_ms"] == [1.0]
        assert block["vector_snapshots_only"] == ["big"]

    def test_raw_block_over_budget_states_the_reason_instead_of_shortening(self) -> None:
        """State why an over-budget raw block is left out instead of shortening it."""
        block = raw_block(
            dt=0.1,
            n_steps=10,
            scalar_traces={"v": np.zeros(10)},
            vector_traces={},
            vector_omitted=[],
            drive=np.zeros(10),
            spikes=[],
            element_budget=5,
        )
        assert block["included"] is False
        assert "states" not in block and "drive" not in block
        assert "above the budget" in str(block["reason"])
        assert block["spike_indices"] == []


class TestCustodyPayload:
    """Custody payloads whose display points are exact raw samples."""

    def test_display_points_are_exact_raw_samples(self) -> None:
        """Map every display point to the raw sample and post-step time it shows."""
        n_steps = 12_345
        dt = 0.1
        rng = np.random.default_rng(7)
        v = rng.standard_normal(n_steps).cumsum()
        drive = np.sin(np.arange(n_steps) * 0.01)
        payload = custody_payload(
            dt=dt,
            n_steps=n_steps,
            layout=_layout("v"),
            initial_state={"v": 0.0},
            final_state={"v": float(v[-1])},
            scalar_traces={"v": v},
            vector_traces={},
            vector_omitted=(),
            drive=drive,
            spikes=[5, 77],
            stats={"rate_hz": 0.0},
        )
        display = payload["display"]
        index = np.array(display["sample_index"])
        assert display["schema_version"] == DISPLAY_SCHEMA_VERSION
        assert display["point_count"] == len(payload["time"]) == len(payload["states"]["v"])
        assert display["point_count"] <= MAX_PLOT_POINTS
        assert payload["states"]["v"] == v[index].tolist()
        assert payload["current_trace"] == drive[index].tolist()
        assert payload["time"] == ((index + 1) * dt).tolist()
        assert payload["raw"]["states"]["v"] == v.tolist()
        assert payload["raw"]["drive"] == drive.tolist()
        assert payload["spikes"] == [5, 77]
        assert payload["observation"]["clock"] == "post-step"
        assert payload["initial_state"] == {"v": 0.0}
        assert payload["final_state"] == {"v": float(v[-1])}
        assert payload["state_layout"]["complete"] is True


class TestFullStateTraces:
    """Full-resolution traces from the raw block, or from the states without one."""

    def test_prefers_included_raw_traces(self) -> None:
        """Return the included raw traces rather than the display states."""
        result = {
            "states": {"v": [1.0, 3.0]},
            "raw": {"included": True, "states": {"v": [1.0, 2.0, 3.0]}},
        }
        assert full_state_traces(result) == {"v": [1.0, 2.0, 3.0]}
        assert full_state_trace(result, "v") == [1.0, 2.0, 3.0]

    def test_falls_back_to_states_for_legacy_or_raw_less_results(self) -> None:
        """Fall back to the states for a legacy, raw-less or state-less raw result."""
        assert full_state_traces({"states": {"v": [1.0]}}) == {"v": [1.0]}
        assert full_state_traces({"states": {"v": [1.0]}, "raw": {"included": True}}) == {
            "v": [1.0]
        }
        assert full_state_traces({"states": {"v": [1.0]}, "raw": {"included": False}}) == {
            "v": [1.0]
        }
        assert full_state_traces({}) == {}
        assert full_state_trace({"states": {}}, "v") == []
