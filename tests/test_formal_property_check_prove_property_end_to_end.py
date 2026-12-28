# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Property checks with the installed SymbiYosys tools

"""Check the verdict and counterexample from real bounded and inductive proofs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import chdir
from pathlib import Path

import pytest

from sc_neurocore.compiler.formal_property_check import (
    PropertyProofResult,
    prove_property,
)
from tests.formal_property_check_support import (
    ACC_RTL,
    ACC_SVA_STRONG,
    ACC_SVA_WEAK,
    BAD_RTL,
    BAD_SVA,
    CAP_RTL,
    CAP_SVA,
    needs_formal,
)
from tools.host_limits import time_limit


@needs_formal
class TestProvePropertyEndToEnd:
    """Real machine-checked property proofs (require the formal toolchain)."""

    def test_bounded_monitor_is_proven(self, tmp_path: Path) -> None:
        """A bounded monitor is proven."""
        result = prove_property(CAP_RTL, CAP_SVA, top="cap", depth=8, workdir=tmp_path)
        assert isinstance(result, PropertyProofResult)
        assert result.proven is True
        assert result.verdict == "PASS"
        assert result.returncode == 0
        assert (result.mode, result.depth, result.engine) == ("bmc", 8, "z3")
        assert (result.counterexample, result.trace_path) == (None, None)
        assert any("returned pass" in line for line in result.summary)

    @pytest.mark.parametrize(
        "checker",
        [
            pytest.param("", id="no checker instance"),
            pytest.param("cap_sva sva_i (.clk(clk), .c(c));", id="checker without an assertion"),
        ],
    )
    def test_a_design_without_an_assertion_is_not_proven(
        self, tmp_path: Path, checker: str
    ) -> None:
        """A checker that the design leaves out, or that only assumes and covers, proves nothing."""
        instance = "cap_sva sva_i (.clk(clk), .c(c));"
        only_covers = CAP_SVA.replace(
            "assert (c <= 4'd15);", "begin assume (c <= 4'd15); cover (c == 4'd3); end"
        )
        rtl, sva = CAP_RTL.replace(instance, checker), only_covers if checker else CAP_SVA
        with pytest.raises(RuntimeError, match="no assertion reaches the design 'cap'"):
            prove_property(rtl, sva, top="cap", depth=4, workdir=tmp_path)

    def test_a_bind_statement_is_no_proof(self, tmp_path: Path) -> None:
        """Yosys ignores or refuses ``bind``, so a checker tied in that way ends in an error."""
        instance = "cap_sva sva_i (.clk(clk), .c(c));"
        with pytest.raises(RuntimeError, match="no assertion reaches|syntax error"):
            prove_property(
                CAP_RTL.replace(instance, ""),
                f"{CAP_SVA}bind cap {instance}\n",
                top="cap",
                depth=4,
                workdir=tmp_path,
            )

    def test_relative_tools_follow_the_proof_to_its_work_directory(self, tmp_path: Path) -> None:
        """The reported counterexample is a real trace even with a relative search path."""
        search = os.pathsep.join(os.path.relpath(p or ".", tmp_path) for p in os.get_exec_path())
        source = Path(__file__).resolve().parents[1] / "src"
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                """import json
import os
import sys
from sc_neurocore.compiler.formal_property_check import prove_property

initial = os.environ["PATH"]
proof = prove_property(sys.argv[1], sys.argv[2], top="bad", depth=8,
                       workdir="job", timeout_s=float(sys.argv[3]))
print(json.dumps([proof.verdict, proof.returncode, proof.trace_path,
                  os.environ["PATH"] == initial]))
""",
                BAD_RTL,
                BAD_SVA,
                str(time_limit(60.0)),
            ],
            cwd=tmp_path,
            env=dict(os.environ, PATH=search, PYTHONPATH=str(source)),
            capture_output=True,
            text=True,
            timeout=time_limit(90.0),
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        verdict, code, trace, unchanged = json.loads(completed.stdout)
        assert (verdict, code, unchanged) == ("FAIL", 2, True)
        assert trace is not None
        wave = (tmp_path / trace).resolve(strict=True)
        assert wave.is_relative_to(tmp_path / "job")
        assert "$enddefinitions" in wave.read_text(encoding="utf-8")

    def test_violating_monitor_is_disproved(self, tmp_path: Path) -> None:
        """A violating monitor is disproved with a counterexample."""
        result = prove_property(BAD_RTL, BAD_SVA, top="bad", depth=8, workdir=tmp_path)
        assert result.proven is False
        assert result.verdict == "FAIL"
        assert result.counterexample is not None
        assert result.trace_path is not None
        assert Path(result.trace_path).exists()

    def test_an_induction_names_the_trace_of_its_counterexample(self, tmp_path: Path) -> None:
        """The base case of an induction finds the violation and writes a trace like bmc."""
        result = prove_property(
            BAD_RTL, BAD_SVA, top="bad", mode="prove", depth=8, workdir=tmp_path
        )
        assert (result.proven, result.verdict) == (False, "FAIL")
        assert result.trace_path is not None
        assert Path(result.trace_path).is_file()

    def test_malformed_rtl_raises(self, tmp_path: Path) -> None:
        """Malformed RTL makes the proof fail."""
        with pytest.raises(RuntimeError, match="did not complete"):
            prove_property("module cap; not verilog", CAP_SVA, top="cap", depth=4, workdir=tmp_path)

    def test_default_workdir_is_created(self, tmp_path: Path) -> None:
        """The default work folder is created."""
        with chdir(tmp_path):
            result = prove_property(CAP_RTL, CAP_SVA, top="cap", depth=6)
        assert result.proven is True
        assert (tmp_path / "cap_property_work").is_dir()

    def test_kinduction_with_strengthening_proves_unbounded(self, tmp_path: Path) -> None:
        """Strengthened k-induction proves the property."""
        # The strengthening lemma makes the accumulator bound 1-inductive, so
        # k-induction proves it unboundedly at a small depth independent of length.
        result = prove_property(
            ACC_RTL, ACC_SVA_STRONG, top="acc", mode="prove", depth=8, workdir=tmp_path
        )
        assert result.proven is True
        assert result.verdict == "PASS"

    def test_kinduction_without_strengthening_is_inconclusive(self, tmp_path: Path) -> None:
        """Unstrengthened k-induction is inconclusive."""
        # The target bound alone is true but not inductive: base case holds, the
        # induction step does not converge -> inconclusive, not disproved.
        result = prove_property(
            ACC_RTL, ACC_SVA_WEAK, top="acc", mode="prove", depth=8, workdir=tmp_path
        )
        assert result.proven is False
        assert result.verdict == "UNKNOWN"
        assert result.counterexample is None


def test_a_missing_solver_is_named(tmp_path: Path) -> None:
    """Without the solver of the engine nothing is written and nothing runs."""
    with pytest.raises(RuntimeError, match="'no_such_solver' SMT solver must be on PATH"):
        prove_property(CAP_RTL, CAP_SVA, top="cap", engine="no_such_solver", workdir=tmp_path)
    assert list(tmp_path.iterdir()) == []
