# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (auto_dispatch) from former test_expif_backends.py

"""Tests of the ExpIF neuron's automatic backend dispatch."""

from __future__ import annotations

import numpy as np
from tests.expif_backends_support import (
    _configured,
    _require_expif_backend,
)


def test_auto_prefers_first_full_parameter_backend() -> None:
    """Route a non-default instance through measured-first Julia."""
    _require_expif_backend("julia")
    auto = _configured()
    expected = _configured()
    auto_trace, auto_spikes = auto.simulate(100, 50.0, backend="auto")
    expected_trace, expected_spikes = expected.simulate(100, 50.0, backend="julia")
    np.testing.assert_array_equal(auto_trace, expected_trace)
    assert (auto_spikes, auto.v, auto.refractory_remaining) == (
        expected_spikes,
        expected.v,
        expected.refractory_remaining,
    )
