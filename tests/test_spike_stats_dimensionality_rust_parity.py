# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The Rust backend of the dimensionality reduction

"""Components, demixed components and factors of the Rust backend against the Python code."""

from __future__ import annotations

import pytest

from tests.dimensionality_backend_support import (
    NEURONS,
    assert_backend_agrees,
    assert_backend_knows_the_limits,
)


@pytest.mark.parametrize("n_neurons", NEURONS)
def test_the_backend_agrees_with_python(n_neurons: int) -> None:
    """All three functions have the values of the Python code from few neurons to many."""
    assert_backend_agrees("rust", n_neurons)


def test_singular_and_constant_counts() -> None:
    """A neuron given twice and counts without variance give what the Python code gives."""
    assert_backend_knows_the_limits("rust")
