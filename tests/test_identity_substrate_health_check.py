# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestHealthCheck from former test_identity_substrate.py

"""Focused suite: TestHealthCheck from former test_identity_substrate.py."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.identity import IdentitySubstrate
from tests.identity_substrate_support import (
    _make_substrate,
)


class TestHealthCheck:
    """The substrate health check."""

    def test_health_check_initial(self) -> None:
        """A fresh substrate is healthy with zero rate."""
        sub = _make_substrate()
        hc = sub.health_check()
        assert hc["is_healthy"] is True
        assert hc["mean_rate"] == 0.0

    def test_health_check_reports_zero_spectral_entropy_for_silent_substrate(self) -> None:
        """A silent substrate has zero spectral entropy."""
        # Once enough silent history accumulates, the population train carries no
        # spectral power, so the spectral entropy collapses to zero.
        sub = _make_substrate()
        for _ in range(110):
            sub.step()
        hc = sub.health_check()
        assert hc["spectral_entropy"] == 0.0

    @pytest.mark.parametrize("neurons", [40, 200, 256])
    def test_health_check_counts_a_step_in_which_many_neurons_fire(self, neurons: int) -> None:
        """The rate is that of the steps with a spike, however many neurons spike at once.

        Between 128 and 256 spikes in one step do not fit into a signed byte.
        """
        sub = IdentitySubstrate(neurons, 2, 2)
        spikes = sub.run(0.12, stimuli_sequence=np.full((120, neurons), 15.0))
        assert spikes.sum(axis=1, dtype=np.int64).max() == neurons
        assert sub.health_check()["mean_rate"] == pytest.approx(spikes.any(axis=1).mean() * 1000.0)
