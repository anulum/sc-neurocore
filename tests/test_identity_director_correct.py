# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestCorrect from former test_identity_director.py

"""Focused suite: TestCorrect from former test_identity_director.py."""

from __future__ import annotations

import numpy as np
from sc_neurocore.identity.director import (
    DirectorController,
)
from tests.identity_director_support import (
    _make_substrate,
)
from unittest.mock import (
    patch,
)


class TestCorrect:
    """Corrections the director applies."""

    def test_correct_rate_too_high(self) -> None:
        """Too high a rate strengthens inhibition."""
        sub = _make_substrate()
        director = DirectorController(sub)
        ie_before = sub.proj_ie.data.copy()
        with patch.object(director, "diagnose", return_value=["rate_too_high"]):
            director.correct()
        # proj_ie *= 1.1 — inhibitory weights are negative, so |w| increases
        assert np.mean(np.abs(sub.proj_ie.data)) > np.mean(np.abs(ie_before)) - 1e-6

    def test_correct_rate_too_low(self) -> None:
        """Too low a rate weakens inhibition."""
        sub = _make_substrate()
        director = DirectorController(sub)
        ie_before = sub.proj_ie.data.copy()
        with patch.object(director, "diagnose", return_value=["rate_too_low"]):
            director.correct()
        # proj_ie *= 0.9 — inhibitory weights |w| decreases
        assert np.mean(np.abs(sub.proj_ie.data)) < np.mean(np.abs(ie_before)) + 1e-6

    def test_correct_silent(self) -> None:
        """Silence weakens inhibitory weights by 10 percent and increments corrections."""
        sub = _make_substrate()
        director = DirectorController(sub)
        ie_before = sub.proj_ie.data.copy()
        with patch.object(director, "diagnose", return_value=["silent"]):
            director.correct()
        np.testing.assert_allclose(sub.proj_ie.data, ie_before * 0.9)
        assert director._corrections_applied == 1

    def test_correct_too_regular(self) -> None:
        """Too regular firing perturbs the excitatory weights."""
        sub = _make_substrate()
        director = DirectorController(sub)
        ee_before = sub.proj_ee.data.copy()
        with patch.object(director, "diagnose", return_value=["too_regular"]):
            director.correct()
        # Weights should change (noise added)
        assert not np.allclose(sub.proj_ee.data, ee_before)

    def test_correct_too_chaotic(self) -> None:
        """Chaotic firing pulls active excitatory weights toward their mean without filling zeros."""
        sub = _make_substrate()
        sub.proj_ee.data[:] = 0.0
        sub.proj_ee.data[:4] = np.array([0.1, 0.5, 0.9, 0.5])
        director = DirectorController(sub)
        zero_mask = sub.proj_ee.data == 0.0
        active_before = sub.proj_ee.data[~zero_mask].copy()
        mean_before = float(active_before.mean())
        with patch.object(director, "diagnose", return_value=["too_chaotic"]):
            director.correct()
        assert np.all(sub.proj_ee.data[zero_mask] == 0.0)
        np.testing.assert_allclose(
            sub.proj_ee.data[~zero_mask],
            mean_before + 0.95 * (active_before - mean_before),
        )
        assert director._corrections_applied == 1

    def test_correct_bursty(self) -> None:
        """Bursty firing strengthens both IE and II inhibitory weights by 5 percent."""
        sub = _make_substrate()
        director = DirectorController(sub)
        ie_before = sub.proj_ie.data.copy()
        ii_before = sub.proj_ii.data.copy()
        with patch.object(director, "diagnose", return_value=["bursty"]):
            director.correct()
        np.testing.assert_allclose(sub.proj_ie.data, ie_before * 1.05)
        np.testing.assert_allclose(sub.proj_ii.data, ii_before * 1.05)
        assert director._corrections_applied == 1

    def test_correct_connectivity_too_dense(self) -> None:
        """Excessive connectivity prunes weak excitatory weights below the threshold."""
        sub = _make_substrate()
        sub.proj_ee.data[:] = 0.5
        sub.proj_ee.data[:3] = np.array([0.001, 0.005, 0.009])
        director = DirectorController(sub)
        with patch.object(director, "diagnose", return_value=["connectivity_too_dense"]):
            director.correct()
        assert np.all(sub.proj_ee.data[:3] == 0.0)
        assert np.all(sub.proj_ee.data[3:] == 0.5)
        assert director._corrections_applied == 1

    def test_correct_connectivity_too_sparse(self) -> None:
        """Too sparse connectivity grows synapses."""
        sub = _make_substrate()
        sub.proj_ee.data[:] = 0.0  # all zero
        director = DirectorController(sub)
        with patch.object(director, "diagnose", return_value=["connectivity_too_sparse"]):
            director.correct()
        # Some weights should be grown
        assert np.any(sub.proj_ee.data > 0)

    def test_correct_healthy_no_action(self) -> None:
        """A healthy substrate is left unchanged."""
        sub = _make_substrate()
        director = DirectorController(sub)
        ee_before = sub.proj_ee.data.copy()
        with patch.object(director, "diagnose", return_value=[]):
            director.correct()
        np.testing.assert_array_equal(sub.proj_ee.data, ee_before)

    def test_corrections_counter(self) -> None:
        """Applied corrections are counted."""
        sub = _make_substrate()
        director = DirectorController(sub)
        assert director._corrections_applied == 0
        with patch.object(director, "diagnose", return_value=["rate_too_high"]):
            director.correct()
        assert director._corrections_applied == 1

    def test_monitor_short_history_and_unknown_diagnosis(self) -> None:
        """Short spike histories report NaN variability and unknown diagnoses leave weights untouched."""
        sub = _make_substrate()
        sub.spike_history.clear()
        director = DirectorController(sub)
        metrics = director.monitor()
        assert metrics["mean_rate"] == 0.0
        assert np.isnan(metrics["cv"])
        assert metrics["n_steps"] == 0

        sub.proj_ee.data = np.array([], dtype=np.float64)
        assert "connectivity_too_sparse" not in director.diagnose()

        ie_before = sub.proj_ie.data.copy()
        with patch.object(director, "diagnose", return_value=["unrecognised_diagnostic"]):
            director.correct()
        np.testing.assert_array_equal(sub.proj_ie.data, ie_before)
        assert director._corrections_applied == 1
