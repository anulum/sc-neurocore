# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Crosstalk of listed waveguide pairs

"""Each listed pair of waveguides is analysed with its own gap and length."""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_neurocore.optics.photonic_emitter import CrosstalkModel
from tests.crosstalk_without_the_engine import answers_without_the_engine, coupling


class TestAnalyzePairs:
    """Crosstalk analysis of explicitly listed waveguide pairs."""

    @pytest.fixture
    def model(self) -> CrosstalkModel:
        """Return a crosstalk model with default parameters."""
        return CrosstalkModel()

    def test_length_mismatch_rejected(self, model: CrosstalkModel) -> None:
        """Pair, gap and length lists of different lengths are refused."""
        with pytest.raises(ValueError):
            model.analyze_pairs(
                pair_indices=[(0, 1), (1, 2)],
                gaps_nm=[200.0],  # mismatched
                coupling_lengths_um=[10.0, 10.0],
            )

    def test_returns_one_entry_per_input_pair(self, model: CrosstalkModel) -> None:
        """Three pairs give three isolation entries."""
        r = model.analyze_pairs(
            pair_indices=[(0, 1), (1, 2), (0, 2)],
            gaps_nm=[200.0, 400.0, 800.0],
            coupling_lengths_um=[10.0, 10.0, 10.0],
        )
        assert r["num_pairs"] == 3
        assert len(r["isolation_db"]) == 3

    def test_isolation_ordering_by_gap(self, model: CrosstalkModel) -> None:
        """Isolation rises with the pair's gap."""
        r = model.analyze_pairs(
            pair_indices=[(0, 1), (1, 2), (0, 2)],
            gaps_nm=[200.0, 400.0, 800.0],
            coupling_lengths_um=[10.0, 10.0, 10.0],
        )
        iso = r["isolation_db"]
        assert iso[0] <= iso[1] <= iso[2]

    def test_empty_input_returns_zero_pairs(self, model: CrosstalkModel) -> None:
        """No pairs give a count of zero."""
        r = model.analyze_pairs(pair_indices=[], gaps_nm=[], coupling_lengths_um=[])
        assert r["num_pairs"] == 0

    def test_a_host_without_the_engine_keeps_the_geometry_of_each_pair(
        self, tmp_path: Path
    ) -> None:
        """Python answers for every pair in the order given, with its own gap and length.

        Parameters
        ----------
        tmp_path : Path
            Folder of the test, for an interpreter in which the engine is not installed.
        """
        gaps, lengths = [180.0, 260.0, 520.0], [8.0, 12.0, 16.0]
        (answer,) = answers_without_the_engine(
            tmp_path / "plain", ("analyze_pairs", [[(0, 1), (1, 3), (2, 4)], gaps, lengths])
        )
        kappa, share, isolation = zip(*map(coupling, gaps, lengths))
        assert answer == {
            "pair_a": [0, 1, 2],
            "pair_b": [1, 3, 4],
            "gap_nm": gaps,
            "coupling_length_um": lengths,
            "coupling_coefficient_per_um": pytest.approx(kappa, rel=1e-9),
            "coupling_ratio": pytest.approx(share, rel=1e-9),
            "isolation_db": pytest.approx(isolation, rel=1e-9),
            "num_pairs": 3,
            "backend": "python",
        }
