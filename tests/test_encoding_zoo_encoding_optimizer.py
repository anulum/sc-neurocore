# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestEncodingOptimizer from former test_encoding_zoo.py

"""Focused suite: TestEncodingOptimizer from former test_encoding_zoo.py."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from sc_neurocore.encoding import (
    EncodingOptimizer,
    burst_encode,
    latency_encode,
    phase_encode,
    rank_order_encode,
    rate_encode,
)

ENCODERS_RANKED: dict[str, Callable[[np.ndarray[Any, Any], int], np.ndarray[Any, Any]]] = {
    "rate": rate_encode,
    "latency": latency_encode,
    "phase": phase_encode,
    "burst": burst_encode,
    "rank_order": rank_order_encode,
}


class TestEncodingOptimizer:
    """Choosing an encoding for data."""

    def test_profile(self) -> None:
        """The profile reports mean, deviation and sparsity."""
        opt = EncodingOptimizer(T=16)
        data = np.random.default_rng(0).random(100)
        stats = opt.profile(data)
        assert "mean" in stats
        assert "std" in stats
        assert "sparsity" in stats
        assert "dynamic_range" in stats

    def test_profile_2d(self) -> None:
        """A 2-D profile reports temporal autocorrelation."""
        opt = EncodingOptimizer(T=16)
        data = np.random.default_rng(0).random((50, 10))
        stats = opt.profile(data)
        assert "temporal_autocorrelation" in stats

    def test_recommend(self) -> None:
        """At least five encodings are ranked by score."""
        opt = EncodingOptimizer(T=16)
        data = np.random.default_rng(0).random(32)
        recs = opt.recommend(data)
        assert len(recs) >= 5
        assert recs[0].score >= recs[-1].score
        for r in recs:
            assert 0 <= r.score <= 1
            assert r.encoding != ""
            assert r.reason != ""

    def test_recommend_sparse_data(self) -> None:
        """Sparse data still gets five recommendations."""
        opt = EncodingOptimizer(T=16)
        data = np.zeros(100)
        data[:5] = 1.0
        recs = opt.recommend(data)
        assert len(recs) >= 5

    def test_unnormalized_data(self) -> None:
        """Unnormalised data still gets five recommendations."""
        opt = EncodingOptimizer(T=16)
        data = np.random.default_rng(0).random(32) * 100 - 50
        recs = opt.recommend(data)
        assert len(recs) >= 5


def test_the_optimizer_ranks_exactly_the_encoders_whose_shape_is_pinned() -> None:
    """The recommendation names are the encoders the shape invariant below covers."""
    recs = EncodingOptimizer(T=8).recommend(np.linspace(0.0, 1.0, 12))
    assert sorted(r.encoding for r in recs) == sorted(ENCODERS_RANKED)


@pytest.mark.parametrize("name", sorted(ENCODERS_RANKED))
def test_every_ranked_encoder_returns_one_row_per_step_and_one_column_per_input(name: str) -> None:
    """Each ranked encoder maps N values over T steps to shape (T, N), as the information score needs."""
    values = np.linspace(0.05, 0.95, 7)
    assert ENCODERS_RANKED[name](values, 16).shape == (16, 7)


def test_each_code_is_read_the_way_it_was_written() -> None:
    """Values that a code tells apart are found again in its spikes, whatever the code."""
    values = np.random.default_rng(1).permutation(np.linspace(0.02, 0.98, 30))
    for advice in EncodingOptimizer(T=64).recommend(values):
        assert advice.info_preserved > 0.9, advice


def test_a_window_too_short_for_the_code_loses_information() -> None:
    """With four steps rank order keeps the first three of thirty values apart, and it shows."""
    values = np.linspace(0.02, 0.98, 30)
    long, short = (
        {
            advice.encoding: advice.info_preserved
            for advice in EncodingOptimizer(T=T).recommend(values)
        }
        for T in (64, 4)
    )
    assert long["rank_order"] == pytest.approx(1.0)
    assert short["rank_order"] < 0.6
    assert short["latency"] < long["latency"]


@pytest.mark.parametrize("shape", [(200, 40), (20, 20, 20)])
def test_the_sample_comes_from_the_whole_array(shape: tuple[int, ...]) -> None:
    """A first row without values does not make the data silent."""
    data = np.random.default_rng(2).random(shape)
    data[0] = 0.0
    advice = {item.encoding: item for item in EncodingOptimizer(T=64).recommend(data)}
    assert advice["rate"].info_preserved > 0.9
    assert advice["latency"].sparsity < 1.0


def test_equal_values_carry_no_information() -> None:
    """Data without differences gives zero for every code, and no warning of a division."""
    with np.errstate(all="raise"):
        for advice in EncodingOptimizer(T=16).recommend(np.full(10, 0.5)):
            assert advice.info_preserved == 0.0
