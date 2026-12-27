# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the Julia sorting-quality backend

"""Isolation distance and L-ratio of the Julia backend against the Python code."""

from __future__ import annotations

import pytest

from tests.julia_requirement import require_julia
from tests.sorting_quality_backend_support import (
    FEATURES,
    assert_backend_agrees,
    assert_backend_needs_data,
)

require_julia()


@pytest.mark.parametrize("n_features", FEATURES)
def test_the_backend_agrees_with_python(n_features: int) -> None:
    """Both metrics have the values of the Python code from one feature to many."""
    assert_backend_agrees("julia", n_features)


def test_a_cluster_needs_two_spikes() -> None:
    """One spike has no spread, so there is no distance."""
    assert_backend_agrees("julia", 2)
    assert_backend_needs_data("julia")
