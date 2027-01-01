# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Global layer metrics and CCW audio parameters

"""Check how SCPN layer values control the CCW audio parameters."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.interfaces.ccw_bridge import create_bridge
from sc_neurocore.scpn.layers import create_full_stack, get_global_metrics, run_integrated_step


class TestScpnMetricsToCcw:
    """Mapping SCPN metrics to CCW parameters."""

    def test_no_metrics_returns_defaults(self) -> None:
        """No metrics give the default parameters."""
        bridge = create_bridge()
        params = bridge.scpn_metrics_to_ccw({})
        # All eight keys present at their neutral defaults.
        assert params["amplitude"] == pytest.approx(0.5)
        assert params["carrier_blend"] == pytest.approx(0.5)
        assert params["schumann_blend"] == pytest.approx(0.5)
        assert params["sacred_geometry_intensity"] == pytest.approx(0.5)
        assert params["binaural_offset"] == pytest.approx(10.0)

    def test_mapped_metric_scaled_into_range(self) -> None:
        """A top metric maps to the top of its range."""
        bridge = create_bridge()
        # l4_cellular_sync -> binaural_offset in [4, 40]; value 1.0 -> 40.
        params = bridge.scpn_metrics_to_ccw({"l4_cellular_sync": 1.0})
        assert params["binaural_offset"] == pytest.approx(40.0)

    def test_mapped_metric_lower_bound(self) -> None:
        """A bottom metric maps to the bottom of its range."""
        bridge = create_bridge()
        params = bridge.scpn_metrics_to_ccw({"l4_cellular_sync": 0.0})
        assert params["binaural_offset"] == pytest.approx(4.0)

    def test_partial_metrics_leave_others_at_default(self) -> None:
        """Unmapped parameters keep their defaults."""
        bridge = create_bridge()
        params = bridge.scpn_metrics_to_ccw({"l1_quantum_coherence": 1.0})
        # modulation_depth mapped into [0.3, 0.8] -> 0.8; carrier_blend untouched.
        assert params["modulation_depth"] == pytest.approx(0.8)
        assert params["carrier_blend"] == pytest.approx(0.5)

    def test_history_is_smoothed_and_window_bounded(self) -> None:
        """The metric history is bounded by its window."""
        bridge = create_bridge()
        # Feed 15 samples of a single metric; the history must cap at the window.
        for _ in range(15):
            bridge.scpn_metrics_to_ccw({"l1_quantum_coherence": 0.5})
        assert len(bridge.metric_history["l1_quantum_coherence"]) == bridge.smoothing_window

    def test_smoothing_averages_recent_values(self) -> None:
        """Smoothing averages the recent values."""
        bridge = create_bridge()
        bridge.scpn_metrics_to_ccw({"l6_planetary_coherence": 0.0})
        params = bridge.scpn_metrics_to_ccw({"l6_planetary_coherence": 1.0})
        # schumann_blend in [0, 1]; smoothed mean of {0.0, 1.0} = 0.5.
        assert params["schumann_blend"] == pytest.approx(0.5)

    def test_global_metrics_reach_both_channels(self) -> None:
        """Compare the first audio block with the six controls of the same layer stack."""
        layers = create_full_stack()
        run_integrated_step(layers, dt=0.01)
        metrics = get_global_metrics(layers)
        bridge = create_bridge()
        controls = bridge.scpn_metrics_to_ccw(metrics)

        depth = 0.3 + 0.5 * metrics["l1"]
        offset = 4.0 + 36.0 * metrics["l4"]
        amplitude = 0.3 + 0.7 * metrics["l5"]
        assert controls["modulation_depth"] == pytest.approx(depth)
        assert controls["carrier_blend"] == pytest.approx(metrics["l2"])
        assert controls["binaural_offset"] == pytest.approx(offset)
        assert controls["amplitude"] == pytest.approx(amplitude)
        assert controls["schumann_blend"] == pytest.approx(metrics["l6"])
        assert controls["sacred_geometry_intensity"] == pytest.approx(metrics["l7"])

        left, right = bridge.generate_binaural_sample(controls, 128)
        phase = 2 * np.pi * np.arange(1, 129) / bridge.params.sample_rate
        envelope = amplitude * (1 - depth * (1 + np.sin(phase * 7.83)) / 2)
        np.testing.assert_allclose(left, envelope * np.sin(phase * 432.0), rtol=0, atol=1e-13)
        np.testing.assert_allclose(
            right, envelope * np.sin(phase * (432.0 + offset)), rtol=0, atol=1e-13
        )

    def test_explicit_metric_and_layer_share_one_window(self) -> None:
        """An explicit metric wins a tie and contributes only once to the moving mean."""
        bridge = create_bridge()
        bridge.scpn_metrics_to_ccw({"l4": 0.25})
        controls = bridge.scpn_metrics_to_ccw({"l4": 1.0, "l4_cellular_sync": 0.75})
        assert controls["binaural_offset"] == pytest.approx(22.0)
        assert bridge.metric_history == {"l4_cellular_sync": [0.25, 0.75]}
