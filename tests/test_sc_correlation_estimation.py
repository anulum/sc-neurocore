# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Stochastic-correlation estimation tests

"""Independent, comonotone, countermonotone, and degenerate SCC contracts."""

from __future__ import annotations

from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from sc_neurocore.core import estimate_scc
from sc_neurocore.encoding.encoders import rate_encode
from tests.sc_correlation_support import _shared_source_streams


def test_scc_independent_streams_near_zero() -> None:
    """Streams from two seeds have next to no correlation."""
    a = rate_encode(np.full(1, 0.5), T=4000, seed=1)[:, 0].astype(np.uint8)
    b = rate_encode(np.full(1, 0.5), T=4000, seed=2)[:, 0].astype(np.uint8)
    assert abs(estimate_scc(a, b)) < 0.1


def test_scc_comonotone_is_plus_one() -> None:
    """Two thresholds on one random source overlap as much as they can."""
    a, b = _shared_source_streams(0.6, 0.4, 5000, seed=3)
    assert estimate_scc(a, b) == pytest.approx(1.0, abs=1e-9)


def test_scc_countermonotone_is_minus_one() -> None:
    """A source and its inverse overlap as little as they can."""
    rng = np.random.default_rng(4)
    u = rng.random(5000)
    a = (u < 0.6).astype(np.uint8)
    b = (u >= 1.0 - 0.4).astype(np.uint8)  # inverted source -> anti-correlated
    assert estimate_scc(a, b) == pytest.approx(-1.0, abs=1e-9)


def test_scc_degenerate_stream_returns_zero() -> None:
    """A stream of ones alone has no correlation with another one."""
    ones = np.ones(100, dtype=np.uint8)
    mixed = np.tile([1, 0], 50).astype(np.uint8)
    assert estimate_scc(ones, mixed) == 0.0


def test_every_pair_of_short_streams_has_the_correlation_of_its_shares() -> None:
    """All pairs of five bits agree with the definition, worked out in fractions of whole numbers."""
    streams = list(product((0, 1), repeat=5))
    for bits_a, bits_b in product(streams, streams):
        share_a, share_b = Fraction(sum(bits_a), 5), Fraction(sum(bits_b), 5)
        both = Fraction(sum(x & y for x, y in zip(bits_a, bits_b, strict=True)), 5)
        excess = both - share_a * share_b
        if excess > 0:
            expected = excess / (min(share_a, share_b) - share_a * share_b)
        elif excess < 0:
            expected = excess / (share_a * share_b - max(share_a + share_b - 1, Fraction(0)))
        else:
            expected = Fraction(0)
        assert estimate_scc(list(bits_a), list(bits_b)) == float(expected), (bits_a, bits_b)


@pytest.mark.parametrize("length", [4_096, 999_986, 10_000_000])
def test_rare_events_keep_their_correlation_in_long_streams(length: int) -> None:
    """One event in each stream is enough to tell avoidance from coincidence, however long they are."""
    first, second = np.zeros((2, length), dtype=np.uint8)
    first[3] = second[length - 1] = 1
    assert estimate_scc(first, second) == -1.0
    assert estimate_scc(1 - first, 1 - second) == -1.0
    assert estimate_scc(first, first) == 1.0
    second[3] = 1
    assert estimate_scc(first, second) == 1.0
