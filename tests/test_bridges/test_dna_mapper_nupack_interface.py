# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestNUPACKInterface from former test_dna_mapper.py

"""Focused suite: TestNUPACKInterface from former test_dna_mapper.py."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import sc_neurocore.bridges.dna_mapper as dna_mapper
from sc_neurocore.bridges.dna_mapper import (
    BitstreamToDNA,
    CrossHybridizationChecker,
    DNACircuitDesign,
    DNAGate,
    DNAStrand,
    GateType,
    NUPACKInterface,
)


class TestNUPACKInterface:
    """Thermodynamic validation."""

    def test_mfe_returns_tuple(self, nupack_interface: NUPACKInterface) -> None:
        """The MFE is an energy and a structure."""
        energy, structure = nupack_interface.compute_mfe("ACGTACGT")
        assert isinstance(energy, float)
        assert isinstance(structure, str)

    def test_pair_probabilities_shape(self, nupack_interface: NUPACKInterface) -> None:
        """Pair probabilities form a square matrix per base."""
        seq = "ACGTACGT"
        probs = nupack_interface.compute_pair_probabilities(seq)
        assert probs.shape == (8, 8)

    def test_fallback_predicts_intramolecular_pairing(self) -> None:
        """The fallback finds a paired, negative-energy fold on a host without NUPACK."""
        interface = NUPACKInterface()
        assert interface.has_nupack is False
        sequence = "GCGCAAAGCGC"

        energy, structure = interface.compute_mfe(sequence)
        probs = interface.compute_pair_probabilities(sequence)

        assert energy < 0.0
        assert "(" in structure and ")" in structure
        assert probs.shape == (len(sequence), len(sequence))
        assert probs[0, -1] > 0.0
        assert probs[1, -2] > 0.0
        assert np.allclose(probs, probs.T)
        assert np.all((probs >= 0.0) & (probs <= 1.0))

    def test_fallback_rejects_invalid_bases_and_handles_empty_or_unpairable_sequences(
        self,
    ) -> None:
        """The fallback rejects bad bases and handles empty sequences."""
        interface = NUPACKInterface()
        assert interface.has_nupack is False

        assert interface.compute_mfe("") == (0.0, "")
        assert not np.any(interface.compute_pair_probabilities("AAAA"))
        with pytest.raises(ValueError, match="invalid bases"):
            interface.compute_mfe("ACGX")

    def test_nupack_backend_path_uses_module_contract(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With NUPACK present, its model results are used."""

        class FakeModel:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs

        class FakeStrand:
            def __init__(self, sequence: str, name: str) -> None:
                self.sequence = sequence
                self.name = name

        class FakePairs:
            def to_array(self) -> np.ndarray[Any, Any]:
                return np.array([[0.0, 0.25], [0.25, 0.0]])

        fake_nupack = SimpleNamespace(
            Model=FakeModel,
            Strand=FakeStrand,
            mfe=lambda strands, model: [SimpleNamespace(energy=-3.5, structure="()")],
            pairs=lambda strands, model: FakePairs(),
        )
        monkeypatch.setattr(dna_mapper, "_HAS_NUPACK", True)
        monkeypatch.setattr(dna_mapper, "nupack", fake_nupack)
        interface = NUPACKInterface(temperature_c=25.0, na_concentration_M=0.5)

        assert interface.has_nupack is True
        assert interface.compute_mfe("AT") == (-3.5, "()")
        assert np.allclose(interface.compute_pair_probabilities("AT"), [[0.0, 0.25], [0.25, 0.0]])

    def test_validate_design(
        self,
        nupack_interface: NUPACKInterface,
        simple_and_circuit: DNACircuitDesign,
    ) -> None:
        """Design validation reports validity, strands, cross-hybridisation, and warnings."""
        report = nupack_interface.validate_design(simple_and_circuit)
        assert "valid" in report
        assert "strand_results" in report
        assert "cross_hybridization" in report
        assert "warnings" in report
        assert isinstance(report["valid"], bool)
        assert report["cross_hybridization"] == []

    def test_validate_design_marks_design_rule_warnings_invalid(self) -> None:
        """Design-rule warnings make the design invalid."""
        design = DNACircuitDesign(
            name="invalid_rules",
            input_strands=[DNAStrand(name="poly_a", sequence="AAAAAAA", role="output")],
        )

        report = NUPACKInterface().validate_design(design)

        assert report["valid"] is False
        assert report["warnings"]

    def test_validate_design_flags_complementary_non_interacting_strands(self) -> None:
        """Two complementary non-interacting strands are flagged and invalidate the design."""
        seq_a = "GATTCCAACCCTGCACATGAG"
        seq_b = seq_a.translate(str.maketrans("ACGT", "TGCA"))[::-1]
        design = DNACircuitDesign(
            name="two_complementary_outputs",
            input_strands=[
                DNAStrand(name="x", sequence=seq_a, role="output"),
                DNAStrand(name="y", sequence=seq_b, role="output"),
            ],
        )

        report = NUPACKInterface().validate_design(design)
        bridge_report = BitstreamToDNA().validate(design)

        expected = [
            {
                "strand_a": "x",
                "strand_b": "y",
                "complementary_run": 21,
                "severity": "high",
            }
        ]
        assert report["warnings"] == []
        assert report["cross_hybridization"] == expected
        assert report["valid"] is False
        assert bridge_report["cross_hybridization"] == expected
        assert bridge_report["valid"] is False

    def test_validate_design_flags_medium_cross_hybridization_across_gates(self) -> None:
        """An 8-base complementary run between strands of different gates is flagged."""
        gate_zero = DNAGate(
            gate_id=0,
            gate_type=GateType.BUFFER,
            input_names=["a"],
            output_name="b",
            strands=[DNAStrand(name="g0_out", sequence="TTTCACGTTACGCTGA", role="output")],
        )
        gate_one = DNAGate(
            gate_id=1,
            gate_type=GateType.BUFFER,
            input_names=["c"],
            output_name="d",
            strands=[DNAStrand(name="g1_out", sequence="TTTCCGTAACGTCAGA", role="output")],
        )
        design = DNACircuitDesign(name="cross_gate_overlap", gates=[gate_zero, gate_one])

        report = NUPACKInterface().validate_design(design)

        assert report["warnings"] == []
        assert report["cross_hybridization"] == [
            {
                "strand_a": "g0_out",
                "strand_b": "g1_out",
                "complementary_run": 8,
                "severity": "medium",
            }
        ]
        assert report["valid"] is False

    def test_validate_design_allows_intended_intra_gate_complementarity(self) -> None:
        """Complementary strands inside the same gate are intended and not flagged."""
        seq_a = "GATTCCAACCCTGCACATGAG"
        seq_b = seq_a.translate(str.maketrans("ACGT", "TGCA"))[::-1]
        gate = DNAGate(
            gate_id=0,
            gate_type=GateType.NOT,
            input_names=["a"],
            output_name="b",
            strands=[
                DNAStrand(name="g0_top", sequence=seq_a, role="translator"),
                DNAStrand(name="g0_bot", sequence=seq_b, role="translator"),
            ],
        )
        design = DNACircuitDesign(name="intra_gate_duplex", gates=[gate])

        report = NUPACKInterface().validate_design(design)

        assert report["warnings"] == []
        assert report["cross_hybridization"] == []
        assert report["valid"] is True
        assert CrossHybridizationChecker().check(design) == [
            {
                "strand_a": "g0_top",
                "strand_b": "g0_bot",
                "complementary_run": 21,
                "severity": "high",
            }
        ]

    def test_validate_design_accepts_orthogonal_non_interacting_strands(self) -> None:
        """Non-interacting strands below the 8-base complementarity threshold stay valid."""
        design = DNACircuitDesign(
            name="orthogonal_outputs",
            input_strands=[
                DNAStrand(name="x", sequence="ACGTCCATGA", role="output"),
                DNAStrand(name="y", sequence="GTTGCACTAC", role="output"),
            ],
        )

        report = NUPACKInterface().validate_design(design)

        assert report["warnings"] == []
        assert report["cross_hybridization"] == []
        assert report["valid"] is True

    def test_validate_design_separates_intra_gate_binding_from_cross_part_overlap(
        self,
    ) -> None:
        """Intra-gate complements stay allowed while top-level-to-gate overlap is flagged."""
        seq_a = "GATTCCAACCCTGCACATGAG"
        seq_b = seq_a.translate(str.maketrans("ACGT", "TGCA"))[::-1]
        gate = DNAGate(
            gate_id=0,
            gate_type=GateType.NOT,
            input_names=["in_0"],
            output_name="out_0",
            strands=[
                DNAStrand(name="g0_top", sequence=seq_a, role="translator"),
                DNAStrand(name="g0_bot", sequence=seq_b, role="translator"),
            ],
        )
        design = DNACircuitDesign(
            name="mixed_intra_and_cross_part",
            output_strands=[DNAStrand(name="out_ext", sequence=seq_b, role="output")],
            gates=[gate],
        )

        report = NUPACKInterface().validate_design(design)

        assert report["warnings"] == []
        assert report["valid"] is False
        assert report["cross_hybridization"] == [
            {
                "strand_a": "out_ext",
                "strand_b": "g0_top",
                "complementary_run": 21,
                "severity": "high",
            }
        ]
        assert (
            CrossHybridizationChecker().check(design, exclude_same_gate=True)
            == report["cross_hybridization"]
        )

    def test_validate_design_distinguishes_antiparallel_from_parallel_complement(
        self,
    ) -> None:
        """Antiparallel 5'->3' reverse complements are flagged while parallel-only ones are not."""
        design_antiparallel = DNACircuitDesign(
            name="antiparallel_run",
            input_strands=[
                DNAStrand(name="a", sequence="GATTCCGA", role="output"),
                DNAStrand(name="b", sequence="TCGGAATC", role="output"),
            ],
        )
        design_parallel_only = DNACircuitDesign(
            name="parallel_only_run",
            input_strands=[
                DNAStrand(name="a", sequence="GATTCCGA", role="output"),
                DNAStrand(name="b", sequence="CTAAGGCT", role="output"),
            ],
        )

        anti_report = NUPACKInterface().validate_design(design_antiparallel)
        para_report = NUPACKInterface().validate_design(design_parallel_only)

        assert anti_report["warnings"] == []
        assert para_report["warnings"] == []
        assert anti_report["cross_hybridization"] == [
            {
                "strand_a": "a",
                "strand_b": "b",
                "complementary_run": 8,
                "severity": "medium",
            }
        ]
        assert anti_report["valid"] is False
        assert para_report["cross_hybridization"] == []
        assert para_report["valid"] is True

    def test_cross_hybridization_checker_ignores_non_acgt_symbols(self) -> None:
        """Non-ACGT placeholders never falsely match as Watson-Crick complements."""
        design = DNACircuitDesign(
            name="non_acgt_placeholders",
            input_strands=[
                DNAStrand(name="a", sequence="NNNNNNNN", role="output"),
                DNAStrand(name="b", sequence="NNNNNNNN", role="output"),
            ],
        )

        assert CrossHybridizationChecker().check(design, exclude_same_gate=True) == []
