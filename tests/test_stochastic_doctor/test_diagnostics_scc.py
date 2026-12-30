# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Stochastic cross-correlation of two bitstreams

"""Compute the correlation of streams whose overlap is known by counting."""

from __future__ import annotations

import numpy as np
import unittest
from sc_neurocore.stochastic_doctor.diagnostics import (
    compute_scc,
)


class TestSCC(unittest.TestCase):
    """SCC computation tests."""

    def test_identical_streams(self) -> None:
        """Identical streams have an SCC of one."""
        a = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 0], dtype=np.uint8)
        scc = compute_scc(a, a)
        self.assertAlmostEqual(scc, 1.0, places=5)

    def test_anticorrelated_streams(self) -> None:
        """Complementary streams have an SCC of minus one."""
        a = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=np.uint8)
        b = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.uint8)
        scc = compute_scc(a, b)
        self.assertAlmostEqual(scc, -1.0, places=5)

    def test_independent_streams(self) -> None:
        """Independent random streams have an SCC near zero."""
        rng = np.random.default_rng(42)
        a = rng.integers(0, 2, size=10000, dtype=np.uint8)
        b = rng.integers(0, 2, size=10000, dtype=np.uint8)
        scc = compute_scc(a, b)
        self.assertLess(abs(scc), 0.1)

    def test_streams_that_overlap_as_chance_would_have_no_correlation(self) -> None:
        """Two half-ones streams that share a quarter of their bits have an SCC of zero."""
        a = np.array([1, 0, 1, 0], dtype=np.uint8)
        b = np.array([1, 1, 0, 0], dtype=np.uint8)
        self.assertEqual(compute_scc(a, b), 0.0)

    def test_half_of_the_possible_overlap_gives_half_the_correlation(self) -> None:
        """The SCC is the share of the largest overlap or avoidance that the ones allow."""
        a = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.uint8)
        more = np.array([1, 1, 1, 0, 1, 0, 0, 0], dtype=np.uint8)
        less = np.array([1, 0, 0, 0, 1, 1, 1, 0], dtype=np.uint8)
        self.assertAlmostEqual(compute_scc(a, more), 0.5, places=12)
        self.assertAlmostEqual(compute_scc(a, less), -0.5, places=12)

    def test_rare_events_keep_their_correlation_in_long_streams(self) -> None:
        """One event in each stream of 1,280,000 bits tells avoidance from coincidence."""
        first, second = np.zeros((2, 1_280_000), dtype=np.uint8)
        first[0] = second[1] = 1
        self.assertEqual(compute_scc(first, second), -1.0)
        self.assertEqual(compute_scc(1 - first, 1 - second), -1.0)
        self.assertEqual(compute_scc(first, first), 1.0)
