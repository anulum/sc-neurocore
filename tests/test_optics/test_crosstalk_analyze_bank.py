# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Crosstalk of a bank of parallel waveguides

"""A uniform bank is judged by its adjacent and its next-nearest pairs."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from sc_neurocore.optics.photonic_emitter import CrosstalkModel
from tests.crosstalk_without_the_engine import answers_without_the_engine, coupling


class TestAnalyzeBank:
    """Crosstalk analysis of a bank of parallel waveguides."""

    @pytest.fixture
    def model(self) -> CrosstalkModel:
        """Return a crosstalk model with default parameters."""
        return CrosstalkModel()

    def test_requires_at_least_one_waveguide(self, model: CrosstalkModel) -> None:
        """A bank without waveguides is refused."""
        with pytest.raises(ValueError):
            model.analyze_bank(waveguides=0, gap_nm=200.0, coupling_length_um=10.0)

    def test_pair_counts_match_bank_size(self, model: CrosstalkModel) -> None:
        """Five waveguides give four adjacent and three next-nearest pairs."""
        r = model.analyze_bank(waveguides=5, gap_nm=200.0, coupling_length_um=10.0)
        assert r["num_near_pairs"] == 4  # N-1 adjacent
        assert r["num_far_pairs"] == 3  # N-2 next-nearest

    def test_single_waveguide_has_no_pairs(self, model: CrosstalkModel) -> None:
        """One waveguide has no pairs and an infinite worst isolation."""
        r = model.analyze_bank(waveguides=1, gap_nm=200.0, coupling_length_um=10.0)
        assert r["num_near_pairs"] == 0
        assert r["num_far_pairs"] == 0
        assert math.isinf(r["worst_isolation_db"])

    def test_isolation_grows_with_gap(self, model: CrosstalkModel) -> None:
        """A wider gap gives a better worst isolation."""
        narrow = model.analyze_bank(waveguides=4, gap_nm=100.0, coupling_length_um=10.0)
        wide = model.analyze_bank(waveguides=4, gap_nm=400.0, coupling_length_um=10.0)
        assert wide["worst_isolation_db"] > narrow["worst_isolation_db"]

    def test_crosstalk_safe_flag_at_20_db_threshold(self, model: CrosstalkModel) -> None:
        """The safe flag holds exactly when the worst isolation exceeds 20 dB."""
        r = model.analyze_bank(waveguides=8, gap_nm=600.0, coupling_length_um=10.0)
        assert (r["worst_isolation_db"] > 20.0) == r["crosstalk_safe"]

    def test_near_pair_couples_more_than_far_pair(self, model: CrosstalkModel) -> None:
        """Adjacent waveguides couple at least as much as next-nearest ones."""
        r = model.analyze_bank(waveguides=4, gap_nm=200.0, coupling_length_um=10.0)
        assert r["adjacent_coupling_ratio"] >= r["next_nearest_coupling_ratio"]

    def test_a_host_without_the_engine_counts_the_pairs_and_weighs_them(
        self, tmp_path: Path
    ) -> None:
        """Python counts the pairs, averages over all of them and reports the worse isolation.

        Parameters
        ----------
        tmp_path : Path
            Folder of the test, for an interpreter in which the engine is not installed.
        """
        bank, single = answers_without_the_engine(
            tmp_path / "plain",
            ("analyze_bank", [6, 250.0, 12.0, 1550.0, 3.48, 1.45]),
            ("analyze_bank", [1, 250.0, 12.0]),
        )
        (_, near, near_db), (_, far, far_db) = coupling(250.0, 12.0), coupling(500.0, 12.0)
        assert near > far
        assert bank == {
            "num_waveguides": 6,
            "num_pairs": 9,
            "num_near_pairs": 5,
            "num_far_pairs": 4,
            "gap_nm": 250.0,
            "coupling_length_um": 12.0,
            "adjacent_coupling_ratio": pytest.approx(near, rel=1e-9),
            "adjacent_isolation_db": pytest.approx(near_db, rel=1e-9),
            "next_nearest_coupling_ratio": pytest.approx(far, rel=1e-9),
            "next_nearest_isolation_db": pytest.approx(far_db, rel=1e-9),
            "worst_isolation_db": pytest.approx(near_db, rel=1e-9),
            "mean_coupling_ratio": pytest.approx((5 * near + 4 * far) / 9, rel=1e-9),
            "max_coupling_ratio": pytest.approx(near, rel=1e-9),
            "crosstalk_safe": near_db > 20.0,
            "backend": "python",
        }
        # One waveguide has no neighbour: nothing couples and the isolation has no limit.
        assert (single["num_pairs"], single["mean_coupling_ratio"]) == (0, 0.0)
        assert (single["max_coupling_ratio"], single["worst_isolation_db"]) == (0.0, math.inf)
        assert single["crosstalk_safe"] is True
