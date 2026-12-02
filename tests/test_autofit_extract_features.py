# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestExtractFeatures from former test_autofit.py

"""Focused suite: TestExtractFeatures from former test_autofit.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.autofit.features import (
    extract_features,
)


class TestExtractFeatures:
    """Extracting spike features from a voltage trace."""

    def test_silent_trace(self) -> None:
        """A silent trace has no spikes and zero rates."""
        v = np.full(100, -1.0)
        feats = extract_features(v, dt=0.1, threshold=0.0)
        assert feats["spike_count"] == 0
        assert feats["firing_rate"] == 0.0
        assert feats["mean_isi"] == 0.0
        assert feats["cv_isi"] == 0.0

    def test_spiking_trace(self) -> None:
        """Two spikes give a positive rate and interval."""
        v = np.zeros(200)
        # Two spikes: voltage goes above threshold at indices 50 and 150
        v[49:55] = [-0.5, 0.5, 1.0, 0.5, -0.5, -1.0]
        v[149:155] = [-0.5, 0.5, 1.0, 0.5, -0.5, -1.0]
        feats = extract_features(v, dt=1.0, threshold=0.0)
        assert feats["spike_count"] == 2
        assert feats["firing_rate"] > 0
        assert feats["mean_isi"] > 0
        assert feats["v_max"] >= 1.0
        assert "ap_height" in feats
        assert "ap_width" in feats

    def test_single_spike_with_clear_width(self) -> None:
        """A single spike has no interval, and its width is its four samples above threshold."""
        v = np.full(100, -1.0)
        v[30:35] = [0.5, 1.0, 1.5, 0.5, -1.0]
        feats = extract_features(v, dt=0.1, threshold=0.0)
        assert feats["spike_count"] == 1
        assert feats["mean_isi"] == 0.0
        assert feats["ap_width"] == pytest.approx(0.4)

    def test_width_is_the_first_spike_run(self) -> None:
        """With two spikes, the width is the first spike's run above threshold (three samples at dt 1)."""
        v = np.zeros(200)
        v[49:55] = [-0.5, 0.5, 1.0, 0.5, -0.5, -1.0]
        v[149:156] = [-0.5, 0.5, 1.0, 1.0, 1.0, 0.5, -1.0]
        feats = extract_features(v, dt=1.0, threshold=0.0)
        assert feats["spike_count"] == 2
        assert feats["ap_width"] == pytest.approx(3.0)

    def test_width_has_no_sample_cap(self) -> None:
        """A run above threshold longer than 100 samples is measured whole."""
        v = np.full(400, -1.0)
        v[10:260] = 1.0
        feats = extract_features(v, dt=0.5, threshold=0.0)
        assert feats["ap_width"] == pytest.approx(125.0)

    def test_width_of_a_run_that_reaches_the_end(self) -> None:
        """A run still above threshold at the end of the trace counts to the last sample."""
        v = np.full(50, -1.0)
        v[44:] = 2.0
        feats = extract_features(v, dt=0.2, threshold=0.0)
        assert feats["ap_width"] == pytest.approx(1.2)

    def test_feature_keys(self) -> None:
        """The feature set has its expected keys."""
        v = np.random.randn(100)
        feats = extract_features(v)
        expected_keys = {
            "spike_times",
            "spike_count",
            "mean_isi",
            "cv_isi",
            "firing_rate",
            "v_rest",
            "v_max",
            "v_min",
            "ap_height",
            "ap_width",
        }
        assert set(feats.keys()) == expected_keys
