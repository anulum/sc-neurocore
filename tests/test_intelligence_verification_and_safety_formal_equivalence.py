# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestFormalEquivalence from former test_intelligence_verification_and_safety.py

"""Focused suite: TestFormalEquivalence from former test_intelligence_verification_and_safety.py."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.neuron_rtl_support import needs_icarus, simulate


class TestFormalEquivalence:
    """Outline of an equivalence argument."""

    def test_basic_sketch(self) -> None:
        """The outline has steps and an assertion."""
        from sc_neurocore.compiler.intelligence import (
            generate_equivalence_sketch,
        )

        s = generate_equivalence_sketch(
            "sc_lif",
            {"v": "a + b * c"},
        )
        assert s.module_name == "sc_lif"
        assert len(s.proof_steps) >= 5
        assert len(s.assertions) == 1
        assert s.quantisation_bound > 0

    def test_multi_equation(self) -> None:
        """Each equation gets an assertion."""
        from sc_neurocore.compiler.intelligence import (
            generate_equivalence_sketch,
        )

        s = generate_equivalence_sketch(
            "sc_izh",
            {"v": "a * b + c", "u": "d * e"},
        )
        assert len(s.assertions) == 2
        assert "CONCLUSION" in s.proof_steps[-1]

    def test_sva_format(self) -> None:
        """Assertions are clocked SVA properties."""
        from sc_neurocore.compiler.intelligence import (
            generate_equivalence_sketch,
        )

        s = generate_equivalence_sketch("sc_lif", {"v": "a + b"})
        assert "assert property" in s.assertions[0]
        assert "posedge clk" in s.assertions[0]

    def test_the_estimate_is_one_step_of_the_format_for_each_operation(self) -> None:
        """The circuit cuts the lower bits, so an operation can lose almost a whole step."""
        from sc_neurocore.compiler.intelligence import generate_equivalence_sketch

        s = generate_equivalence_sketch("sc_lif", {"v": "a + b * c", "u": "-v / d"}, fraction=8)
        assert s.quantisation_bound == 4 / 256
        assert "estimated" in s.proof_steps[-1]
        assert "has to confirm it" in s.proof_steps[-1]

    @needs_icarus
    def test_the_template_accepts_the_estimate_and_no_more(self, tmp_path: Path) -> None:
        """The compared expression holds up to three steps in both directions and fails at four."""
        from sc_neurocore.compiler.intelligence import generate_equivalence_sketch

        s = generate_equivalence_sketch("sc_lif", {"v": "a + b * c - d"})
        found = re.fullmatch(
            r"assert property \(@\(posedge clk\) disable iff \(rst\) (.+)\);", s.assertions[0]
        )
        assert found is not None
        bench = f"""
module bench;
    reg signed [15:0] v_next, v_ref;
    integer reference, difference;
    initial begin
        for (reference = -32764; reference <= 32763; reference = reference + 65527)
            for (difference = -4; difference <= 4; difference = difference + 1) begin
                v_ref = reference;
                v_next = reference + difference;
                $display("%0d %0d", difference, {found[1]});
            end
        v_ref = -32768;
        v_next = 32767;
        $display("wrapped %0d", {found[1]});
        $finish(0);
    end
endmodule
"""
        lines = [f"{d} {int(abs(d) <= 3)}" for d in range(-4, 5)]
        assert simulate(tmp_path, bench) == [*lines, *lines, "wrapped 0"]

    @needs_icarus
    @pytest.mark.parametrize("width", [16, 32, 64])
    def test_the_ends_of_the_range_are_no_equal_words(self, width: int, tmp_path: Path) -> None:
        """The difference of the largest and the smallest word is not taken for one step."""
        from sc_neurocore.compiler.intelligence import generate_equivalence_sketch

        s = generate_equivalence_sketch("sc_lif", {"v": "a + b * c - d"}, data_width=width)
        found = re.fullmatch(
            r"assert property \(@\(posedge clk\) disable iff \(rst\) (.+)\);", s.assertions[0]
        )
        assert found is not None
        bench = f"""
module bench;
    localparam signed [{width - 1}:0] LOW = {{1'b1, {{{width - 1}{{1'b0}}}}}};
    localparam signed [{width - 1}:0] HIGH = {{1'b0, {{{width - 1}{{1'b1}}}}}};
    reg signed [{width - 1}:0] v_next, v_ref;
    initial begin
        v_ref = LOW; v_next = HIGH; #1 $display("%0d", {found[1]});
        v_ref = HIGH; v_next = LOW; #1 $display("%0d", {found[1]});
        v_ref = HIGH; v_next = HIGH - 3; #1 $display("%0d", {found[1]});
        v_ref = LOW; v_next = LOW + 4; #1 $display("%0d", {found[1]});
        $finish(0);
    end
endmodule
"""
        assert simulate(tmp_path, bench) == ["0", "0", "1", "0"]

    def test_the_bound_has_room_for_more_steps_than_the_words_can_count(self) -> None:
        """Twenty operations need six signed bits, also beside words of four."""
        from sc_neurocore.compiler.intelligence import generate_equivalence_sketch

        s = generate_equivalence_sketch("sc_lif", {"v": "a" + " + b" * 20}, data_width=4)
        assert s.assertions[0].endswith(" v_next - v_ref <= 6'sd20 && v_ref - v_next <= 6'sd20);")
