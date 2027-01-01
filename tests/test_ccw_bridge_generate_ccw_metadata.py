# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — CCW metadata from SCPN steps and glyphs

"""Check how the CCW bridge reads layer outputs and glyphs."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.interfaces.ccw_bridge import create_bridge
from sc_neurocore.scpn.layers import create_full_stack, get_global_metrics, run_integrated_step


class TestGenerateCcwMetadata:
    """Building CCW metadata from SCPN output."""

    def test_extracts_numeric_coherence_metrics(self) -> None:
        """Numeric coherence metrics are extracted."""
        bridge = create_bridge()
        outputs = {"l1": {"coherence": 0.5, "count": 3}}
        meta = bridge.generate_ccw_metadata(outputs)
        assert meta["scpn_metrics"]["l1_coherence"] == pytest.approx(0.5)
        assert meta["scpn_metrics"]["l1_count"] == pytest.approx(3.0)
        assert meta["bridge_version"] == "1.0.0"
        assert isinstance(meta["timestamp"], float)

    def test_non_dict_output_is_ignored(self) -> None:
        """Output that is not a dict gives no metrics."""
        bridge = create_bridge()
        meta = bridge.generate_ccw_metadata({"l1": [1, 2, 3]})
        assert meta["scpn_metrics"] == {}

    def test_unrelated_layer_value_is_ignored(self) -> None:
        """An unrelated activity value cannot stand in for coherence."""
        bridge = create_bridge()
        meta = bridge.generate_ccw_metadata({"l1": {"activity": 0.9}})
        assert meta["scpn_metrics"] == {}

    def test_non_numeric_values_are_skipped(self) -> None:
        """Non-numeric values are skipped."""
        bridge = create_bridge()
        outputs = {"l1": {"coherence": 0.5, "label": "text"}}
        meta = bridge.generate_ccw_metadata(outputs)
        assert meta["scpn_metrics"] == {"l1_coherence": 0.5}

    def test_explicit_glyph_vector_populates_vibrana(self) -> None:
        """A given glyph vector sets the visual mode."""
        bridge = create_bridge()
        glyph = np.array([0.0, 0.0, 0.8, 0.0, 0.0, 0.4])
        meta = bridge.generate_ccw_metadata({}, glyph_vector=glyph)
        assert meta["vibrana_visual"]["mode"] == "theurgic"
        assert meta["mode"] == "theurgic"

    def test_glyph_vector_recovered_from_l7_output(self) -> None:
        """The glyph vector is taken from layer 7 output."""
        bridge = create_bridge()
        glyph = np.array([0.9, 0.9, 0.1, 0.0, 0.0, 0.0])
        meta = bridge.generate_ccw_metadata({"l7": {"glyph_vector": glyph}})
        assert meta["vibrana_visual"]["mode"] == "cosmic"

    def test_l7_without_glyph_vector_leaves_vibrana_empty(self) -> None:
        """Layer 7 output without a glyph vector leaves no visual."""
        bridge = create_bridge()
        meta = bridge.generate_ccw_metadata({"l7": {"something_else": 1.0}})
        assert meta["vibrana_visual"] == {}

    def test_no_glyph_and_no_l7_leaves_vibrana_empty(self) -> None:
        """Without a glyph vector or layer 7 there is no visual."""
        bridge = create_bridge()
        meta = bridge.generate_ccw_metadata({"l1": {"coherence": 0.2}})
        assert meta["vibrana_visual"] == {}

    def test_step_controls_agree_with_the_global_reading(self) -> None:
        """Use the four scalars present in both public representations of one step."""
        layers = create_full_stack()
        step = run_integrated_step(layers, dt=0.01)
        global_controls = create_bridge().scpn_metrics_to_ccw(get_global_metrics(layers))
        metadata = create_bridge().generate_ccw_metadata(step)
        controls = metadata["ccw_audio"]
        metrics = metadata["scpn_metrics"]

        assert metrics["l1_coherence"] == step["l1"]["coherence"]
        assert metrics["l4_synchronization"] == step["l4"]["synchronization"]
        for key in (
            "modulation_depth",
            "binaural_offset",
            "schumann_blend",
            "sacred_geometry_intensity",
        ):
            assert controls[key] == pytest.approx(global_controls[key])
        assert controls["carrier_blend"] == 0.5
        assert controls["amplitude"] == 0.5
        assert create_bridge().scpn_metrics_to_ccw(metrics) == pytest.approx(controls)

    def test_explicit_fields_do_not_need_an_unrelated_coherence_key(self) -> None:
        """Preserve the scalar names and ignore unrelated neighbours and arrays."""
        outputs = {
            "l2": {"neurochemical_activity": np.float32(0.25), "count": 4},
            "l4": {"synchronization": 0.25, "cellular_sync": 0.75},
            "l5": {"organismal_coherence": 0.75},
            "l6": {"planetary_coherence": np.array([0.25, 0.5])},
            "l7": {"symbolic_health": 0.625, "other": 3},
        }
        metadata = create_bridge().generate_ccw_metadata(outputs)
        assert metadata["scpn_metrics"] == {
            "l2_neurochemical_activity": 0.25,
            "l4_synchronization": 0.25,
            "l4_cellular_sync": 0.75,
            "l5_organismal_coherence": 0.75,
            "l7_symbolic_health": 0.625,
        }
        assert metadata["ccw_audio"]["carrier_blend"] == 0.25
        assert metadata["ccw_audio"]["binaural_offset"] == 31.0
        assert metadata["ccw_audio"]["amplitude"] == pytest.approx(0.825)
        assert metadata["ccw_audio"]["sacred_geometry_intensity"] == 0.625
