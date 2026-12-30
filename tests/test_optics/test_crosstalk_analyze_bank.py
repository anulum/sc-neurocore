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
import sys
from operator import methodcaller
from pathlib import Path

import pytest

from sc_neurocore.optics.photonic_emitter import CrosstalkModel, WaveguidePair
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
        """At this short coupling length the closer pair transfers more power."""
        r = model.analyze_bank(waveguides=4, gap_nm=200.0, coupling_length_um=10.0)
        assert r["adjacent_coupling_ratio"] >= r["next_nearest_coupling_ratio"]

    def test_a_second_neighbour_changes_the_verdict_only_when_present(
        self, model: CrosstalkModel
    ) -> None:
        """At 200 µm the near pair has almost returned its power to the input guide.

        Parameters
        ----------
        model : CrosstalkModel
            Model of the parallel runs.
        """
        two = model.analyze_bank(2, 200.0, 200.0)
        three = model.analyze_bank(3, 200.0, 200.0)
        (_, near, near_db), (_, far, far_db) = coupling(200.0, 200.0), coupling(400.0, 200.0)
        assert near_db > 20.0 > far_db
        assert two["num_far_pairs"] == 0
        assert two["worst_isolation_db"] == pytest.approx(near_db, abs=1e-11)
        assert (
            two["mean_coupling_ratio"]
            == two["max_coupling_ratio"]
            == pytest.approx(near, abs=1e-14)
        )
        assert two["crosstalk_safe"] is True
        assert three["num_far_pairs"] == 1
        assert three["worst_isolation_db"] == pytest.approx(far_db, abs=1e-11)
        assert three["max_coupling_ratio"] == pytest.approx(far, abs=1e-14)
        assert three["mean_coupling_ratio"] == pytest.approx((2 * near + far) / 3, abs=1e-14)
        assert three["crosstalk_safe"] is False

    @pytest.mark.parametrize(
        ("gap", "length", "wavelength", "core", "clad", "expected_db"),
        [
            (10000.0, 0.5, 1550.0, math.nextafter(1.45, math.inf), 1.45, 19.899117970202155),
            (10000.0, 0.5, 1550.0, 1.45000001, 1.45, 19.9588650514915),
            (10000.0, 0.5, 1550.0, 1.450001, 1.45, 20.496790473577267),
            (2e-306, 0.5, 1550.0, 1e308, 1.45, 26.929117048206642),
            (5e307, 0.5, 1550.0, 1e-307, 5e-308, 20.051058365528682),
            (0.02, 0.0005, 0.5, 3.48, 1.45, 16.992138939108894),
            (0.1, 0.0005, 0.5, 0.09, 0.04, 11.053984964651129),
        ],
    )
    def test_contrast_in_a_bank_and_a_pair(
        self,
        model: CrosstalkModel,
        gap: float,
        length: float,
        wavelength: float,
        core: float,
        clad: float,
        expected_db: float,
    ) -> None:
        """Resolve both a one-step index difference and a large finite contrast.

        Parameters
        ----------
        model : CrosstalkModel
            Model of the parallel runs.
        gap : float
            Separation in nm, chosen to keep the expected coupling measurable.
        length : float
            Coupling length in micrometres.
        wavelength : float
            Vacuum wavelength in nanometres.
        core : float
            Refractive index of the core.
        clad : float
            Refractive index of the cladding.
        expected_db : float
            Isolation from the coupled-mode equations at 58 decimal digits, starting
            with the exact binary64 indices.
        """
        single = WaveguidePair(
            gap_nm=gap,
            coupling_length_um=length,
            wavelength_nm=wavelength,
            core_index=core,
            cladding_index=clad,
        )
        bank = model.analyze_bank(3, gap, length, wavelength, core, clad)
        pair = model.analyze_pairs([(0, 1)], [gap], [length], wavelength, core, clad)
        assert single.isolation_db == pytest.approx(expected_db, abs=1e-12)
        assert bank["worst_isolation_db"] == pytest.approx(expected_db, abs=1e-12)
        assert pair["isolation_db"][0] == pytest.approx(expected_db, abs=1e-12)
        assert bank["crosstalk_safe"] is (expected_db > 20.0)

    def test_unrepresentable_wavelength_or_phase_rejects_the_request(
        self, model: CrosstalkModel
    ) -> None:
        """Refuse an undefined phase even if it occurs only on the last pair.

        Parameters
        ----------
        model : CrosstalkModel
            Model of the parallel runs.
        """
        for wavelength, length, field in (
            (math.ulp(0.0), 0.0, "wavelength_nm"),
            (1e-315, 0.0, "phase"),
            (1.0, sys.float_info.max, "phase"),
        ):
            with pytest.raises(ValueError, match=field):
                WaveguidePair(gap_nm=0.0, coupling_length_um=length, wavelength_nm=wavelength)
            with pytest.raises(ValueError, match=field):
                model.analyze_bank(2, 0.0, length, wavelength)
            with pytest.raises(ValueError, match=field):
                model.analyze_pairs([(0, 1), (1, 2)], [200.0, 0.0], [1.0, length], wavelength)

    def test_pair_count_can_exceed_the_machine_word(self, model: CrosstalkModel) -> None:
        """A bank describes its neighbours without allocating one object per waveguide.

        Parameters
        ----------
        model : CrosstalkModel
            Model of the parallel runs.
        """
        count = sys.maxsize + 3
        bank = model.analyze_bank(count, 200.0, 200.0)
        assert bank["num_pairs"] == 2 * count - 3
        near = bank["adjacent_coupling_ratio"]
        far = bank["next_nearest_coupling_ratio"]
        expected = ((count - 1) * near + (count - 2) * far) / (2 * count - 3)
        assert bank["mean_coupling_ratio"] == pytest.approx(expected, abs=1e-14)
        largest = 2 * sys.maxsize + 1
        assert model.analyze_bank(largest, 200.0, 200.0)["num_pairs"] == 2 * largest - 3
        with pytest.raises(OverflowError, match="waveguides"):
            model.analyze_bank(largest + 1, 200.0, 200.0)
        with pytest.raises(OverflowError, match="pair_indices"):
            model.analyze_pairs([(0, largest + 1)], [200.0], [200.0])

    def test_invalid_geometry_is_rejected_for_the_entire_request(
        self, model: CrosstalkModel
    ) -> None:
        """Reject bad guide counts and a bad second row before returning any results.

        Parameters
        ----------
        model : CrosstalkModel
            Model of the parallel runs.
        """
        with pytest.raises(TypeError, match="waveguides"):
            model.analyze_bank(True, 200.0, 10.0)
        with pytest.raises(ValueError, match="waveguides"):
            model.analyze_bank(-1, 200.0, 10.0)
        with pytest.raises(ValueError, match="gap_nm"):
            model.analyze_bank(3, sys.float_info.max, 10.0)
        with pytest.raises(ValueError, match="distinct"):
            model.analyze_pairs([(0, 1), (2, 2)], [200.0, 200.0], [10.0, 5.0])
        with pytest.raises(ValueError, match="gap_nm"):
            model.analyze_pairs([(0, 1), (1, 2)], [200.0, -1.0], [10.0, 5.0])
        with pytest.raises(ValueError, match="length_um"):
            model.analyze_pairs([(0, 1), (1, 2)], [200.0, 200.0], [10.0, math.nan])

    def test_a_rejected_reading_leaves_the_registered_coupler_usable(
        self, model: CrosstalkModel
    ) -> None:
        """Keep the pair, its isolation and the power split across invalid requests.

        Parameters
        ----------
        model : CrosstalkModel
            Analyzer that retains the physical pair between requests.
        """
        pair = WaveguidePair(gap_nm=200.0, coupling_length_um=200.0)
        model.add_pair(pair)
        bank = model.analyze_bank(2, pair.gap_nm, pair.coupling_length_um)
        with pytest.raises(TypeError, match="WaveguidePair"):
            methodcaller("add_pair", bank)(model)
        with pytest.raises(TypeError, match="WaveguidePair"):
            methodcaller("transfer_matrix", bank)(model)
        with pytest.raises(ValueError, match="two"):
            methodcaller("compute_crosstalk", pair, (1.0,))(model)
        with pytest.raises(ValueError, match="finite"):
            model.compute_crosstalk(pair, (1.0, math.inf))

        assert model.worst_case_isolation() == pytest.approx(bank["worst_isolation_db"])
        through, coupled = model.compute_crosstalk(pair, (1.0, 0.0))
        assert through + coupled == pytest.approx(1.0)
        assert coupled == pytest.approx(bank["max_coupling_ratio"])

    def test_material_is_checked_even_without_pairs(self, model: CrosstalkModel) -> None:
        """An empty batch must still describe a guiding material.

        Parameters
        ----------
        model : CrosstalkModel
            Model of the parallel runs.
        """
        with pytest.raises(ValueError, match="core_index"):
            model.analyze_pairs([], [], [], core_index=1.45, cladding_index=1.45)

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
