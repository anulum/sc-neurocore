# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestFIMFeedback from former test_fim_symmetry_dynamics.py

"""Focused suite: TestFIMFeedback from former test_fim_symmetry_dynamics.py."""

from __future__ import annotations

import numpy as np
from tests.fim_symmetry_dynamics_support import (
    _make_self_connected_network,
)


class TestFIMFeedback:
    """Self-observation feedback through the FIM term."""

    def test_fim_zero_lambda_no_effect(self) -> None:
        """fim_lambda=0 produces identical finite non-negative weights across seeded runs."""
        net_a, proj_a, _ = _make_self_connected_network(fim_lambda=0.0)
        net_b, proj_b, _ = _make_self_connected_network(fim_lambda=0.0)
        w_before = proj_a.data.copy()
        net_a.run(duration=0.01, dt=0.001)
        net_b.run(duration=0.01, dt=0.001)
        assert proj_a.data.shape == w_before.shape
        assert np.all(np.isfinite(proj_a.data))
        assert np.all(proj_a.data >= 0.0)
        np.testing.assert_array_equal(proj_a.data, proj_b.data)

    def test_fim_positive_lambda_modifies_weights(self) -> None:
        """fim_lambda>0 should produce different weight trajectory than lambda=0."""
        net0, proj0, _ = _make_self_connected_network(n=20, fim_lambda=0.0)
        net1, proj1, _ = _make_self_connected_network(n=20, fim_lambda=5.0)
        net0.run(duration=0.1, dt=0.001)
        net1.run(duration=0.1, dt=0.001)
        # Weight trajectories should differ
        diff = np.mean(np.abs(proj0.data - proj1.data))
        assert diff > 0.001, f"FIM had no effect on weights (diff={diff:.6f})"

    def test_fim_weights_stay_nonnegative(self) -> None:
        """FIM correction should never push weights below zero."""
        net, proj, mon = _make_self_connected_network(n=20, fim_lambda=10.0)
        net.run(duration=0.2, dt=0.001)
        assert np.all(proj.data >= 0), "negative weight after FIM correction"

    def test_fim_network_attribute(self) -> None:
        """Network should store fim_lambda."""
        net, _, _ = _make_self_connected_network(fim_lambda=3.14)
        assert net.fim_lambda == 3.14
