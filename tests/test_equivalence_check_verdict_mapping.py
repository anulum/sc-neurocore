# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Results of real equivalence runs

"""Read the results of real SymbiYosys runs: a proof, a refutation and an open induction."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from sc_neurocore.compiler.equivalence_check import prove_equivalence
from tests.equivalence_check_support import (
    _TINY_DUT,
    _TINY_PORTS,
    _TINY_REF,
    _TINY_REF_BAD,
    _needs_formal,
)
from tests.studio_linked_installation import REPOSITORY, run_in_installation

#: The output shows the hidden clock only at one tick, so no six steps tell two clocks apart.
_HIDDEN_CLOCK = """
module {name}(
    input wire clk, input wire rst_n, input wire [7:0] a, input wire [7:0] b, output reg [7:0] y
);
    reg [7:0] ticks;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin ticks <= 0; y <= 0; end
        else begin ticks <= ticks + 1; y <= (ticks == 200) ? a : b; end
endmodule
"""

_REFUTE = """
import json, sys
from pathlib import Path
from sc_neurocore.compiler.equivalence_check import prove_equivalence
from tests.equivalence_check_support import _TINY_DUT, _TINY_PORTS, _TINY_REF_BAD
result = prove_equivalence(
    _TINY_DUT, _TINY_REF_BAD, _TINY_PORTS, dut_top="tiny_dut", ref_top="tiny_ref", workdir=Path(sys.argv[1])
)
print(json.dumps({"result": [result.proven, result.verdict, result.returncode, result.counterexample]}))
"""


@_needs_formal
class TestVerdictMapping:
    """Results of :func:`prove_equivalence` on designs of a few registers."""

    def test_a_proof_keeps_the_summary_of_the_solver(self, tmp_path: Path) -> None:
        """A proven pair has no counterexample, no trace and the summary lines of its run."""
        result = prove_equivalence(
            _TINY_DUT,
            _TINY_REF,
            _TINY_PORTS,
            dut_top="tiny_dut",
            ref_top="tiny_ref",
            workdir=tmp_path,
        )
        assert (result.proven, result.verdict, result.returncode) == (True, "PASS", 0)
        assert (result.mode, result.depth, result.engine) == ("bmc", 6, "z3")
        assert result.counterexample is result.trace_path is None
        assert any("engine_0 (smtbmc z3) returned pass" in line for line in result.summary)

    def test_a_refutation_names_its_trace(self, tmp_path: Path) -> None:
        """A refuted pair gives the trace below the job folder and the assertion of the miter."""
        result = prove_equivalence(
            _TINY_DUT,
            _TINY_REF_BAD,
            _TINY_PORTS,
            dut_top="tiny_dut",
            ref_top="tiny_ref",
            workdir=tmp_path,
        )
        assert (result.proven, result.verdict, result.returncode) == (False, "FAIL", 2)
        assert result.counterexample is not None
        assert result.counterexample.startswith("failed assertion equiv_miter.")
        assert result.trace_path == str(tmp_path / "equiv_miter_bmc" / "engine_0" / "trace.vcd")
        assert Path(result.trace_path).is_file()

    def test_an_open_induction_is_neither_proof_nor_refutation(self, tmp_path: Path) -> None:
        """Two equal designs whose hidden clocks may start apart are not called different."""
        result = prove_equivalence(
            _HIDDEN_CLOCK.format(name="tiny_dut"),
            _HIDDEN_CLOCK.format(name="tiny_ref"),
            _TINY_PORTS,
            dut_top="tiny_dut",
            ref_top="tiny_ref",
            mode="prove",
            workdir=tmp_path,
        )
        assert (result.proven, result.verdict, result.returncode) == (False, "UNKNOWN", 4)
        assert result.counterexample is result.trace_path is None
        assert any("returned FAIL for induction" in line for line in result.summary)

    def test_a_refutation_without_a_named_assertion_is_still_one(self, tmp_path: Path) -> None:
        """The result says that an assertion failed where the launcher does not name it.

        The launcher runs the real solver and drops the lines that name the
        assertion, as a SymbiYosys without them prints its log.
        """
        real, search = shutil.which("sby"), os.environ["PATH"]
        assert real is not None
        launcher = tmp_path / "programs" / "sby"
        launcher.parent.mkdir()
        launcher.write_text(
            '#!/bin/sh\n"$REAL_SBY" "$@" | grep -v "failed assertion"\nexit 2\n', encoding="utf-8"
        )
        launcher.chmod(0o700)
        answer = run_in_installation(
            REPOSITORY / "src",
            _REFUTE,
            str(tmp_path / "work"),
            environment={"REAL_SBY": real, "PATH": f"{launcher.parent}{os.pathsep}{search}"},
        )
        assert answer == {"result": [False, "FAIL", 2, "assertion failed"]}
