# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — proofs of network contracts with the installed SymbiYosys

"""``formal verify-network --run-symbiyosys`` proves true contracts and refutes false ones.

The generated network has two outputs that see the same three inputs. With every input active
it spikes in every second sample, and both outputs spike together.
"""

from __future__ import annotations

import contextlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from tests.cli_test_support import run_cli
from tests.formal_proof_tools import needs_proofs, program_before, proof_run

_NAME = "dense_lif_frontier_fixture"
#: A bound that the network meets, for the contracts beside the one under test.
_LOOSE = ("--window-cycles", "8", "--max-spikes", "8")


def _verify(out_dir: Path, *options: str) -> tuple[int, dict[str, Any]]:
    """Run the command with SymbiYosys and return its status and its account of the run."""
    arguments = ["formal", "verify-network", "--module-name", _NAME, "--input-width", "3"]
    status = run_cli(
        *arguments, "--output-width", "2", "--run-symbiyosys", "--output", str(out_dir), *options
    )
    report = json.loads((out_dir / "formal_rate_bound_report.json").read_text(encoding="utf-8"))
    run: dict[str, Any] = report["symbiyosys"]
    assert run["requested"] is True
    return status, run


@needs_proofs
@pytest.mark.parametrize(
    "contract",
    [
        ("--max-spikes", "4"),
        ("--refractory-cycles", "1"),
        ("--coactivation-cap", "2"),
        ("--population-silence", "2,1"),
        ("--output-index", "1", "--refractory-cycles", "1"),
    ],
    ids=["rate", "refractory", "coactivation", "silence", "second-output"],
)
def test_a_contract_that_the_network_keeps_is_proven(
    contract: tuple[str, ...], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """No input within the depth breaks the contract."""
    status, run = _verify(tmp_path, *_LOOSE, *contract)
    assert (status, run["status"], run["verdict"]) == (0, "passed", "PASS"), run["stdout"]
    assert run["returncode"] == 0
    assert run["command"] == ["sby", "-f", f"{_NAME}.sby"]
    assert capsys.readouterr().out.splitlines()[-1] == "SymbiYosys passed"


@needs_proofs
@pytest.mark.parametrize(
    ("contract", "assertion"),
    [
        (("--window-cycles", "8", "--max-spikes", "3"), "rate_bound_sva_i.a_output0_rate_bound"),
        ((*_LOOSE, "--refractory-cycles", "2"), "refractory_sva_i.a_output0_refractory"),
        (
            (*_LOOSE, "--antagonistic-pair", "0,1"),
            "antagonistic_sva_i.a_output0_output1_exclusion",
        ),
        (
            (*_LOOSE, "--temporal-separation", "0,1,2"),
            "temporal_separation_sva_i.a_output0_output1_temporal_separation",
        ),
        (
            (*_LOOSE, "--coactivation-cap", "1"),
            "population_coactivation_sva_i.a_population_coactivation_cap",
        ),
        (
            (*_LOOSE, "--population-silence", "2,2"),
            "population_silence_sva_i.a_population_silence_after_coactivation",
        ),
        (
            (*_LOOSE, "--population-inactivity", "3"),
            "population_inactivity_sva_i.a_population_inactivity_bound",
        ),
    ],
    ids=["rate", "refractory", "exclusion", "separation", "coactivation", "silence", "inactivity"],
)
def test_a_contract_that_the_network_breaks_is_refuted_and_named(
    contract: tuple[str, ...],
    assertion: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The command names the broken contract and the trace that shows it, and ends with 1."""
    status, run = _verify(tmp_path, *contract)
    assert (status, run["status"], run["verdict"]) == (1, "failed", "FAIL"), run["stdout"]
    assert run["returncode"] == 2
    (violation,) = run["violations"]
    assert violation.startswith(f"failed assertion {_NAME}_proof.{_NAME}_{assertion} at ")
    assert Path(run["trace"]).is_file()
    assert capsys.readouterr().out.splitlines()[-3:] == [
        "SymbiYosys failed: returncode=2",
        f"  {violation}",
        f"  trace: {run['trace']}",
    ]


@needs_proofs
def test_a_job_in_a_relative_folder_finds_its_files_and_runs_twice(tmp_path: Path) -> None:
    """The job runs in its own folder, and a second run replaces what the first one left."""
    with contextlib.chdir(tmp_path):
        for _ in range(2):
            status, run = _verify(Path("build/formal"), *_LOOSE)
            assert (status, run["verdict"]) == (0, "PASS"), run["stdout"] + run["stderr"]
    assert (tmp_path / "build" / "formal" / _NAME / "config.sby").is_file()


@needs_proofs
def test_an_induction_that_does_not_converge_proves_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The bound holds, but the induction starts from states that the network never reaches."""
    status, run = _verify(tmp_path, *_LOOSE, "--formal-mode", "prove", "--formal-depth", "4")
    assert (status, run["status"], run["verdict"]) == (1, "no_verdict", "UNKNOWN"), run["stdout"]
    assert "violations" not in run
    assert capsys.readouterr().out.splitlines()[-2:] == [
        f"SymbiYosys gave no verdict: returncode={run['returncode']}",
        "  The run found neither a proof nor a counterexample.",
    ]


@needs_proofs
def test_an_induction_names_the_contract_that_a_real_run_breaks(tmp_path: Path) -> None:
    """Only the counterexample from the reset counts, not the one of the induction step."""
    status, run = _verify(tmp_path, *_LOOSE, "--formal-mode", "prove", "--coactivation-cap", "1")
    assert (status, run["verdict"]) == (1, "FAIL"), run["stdout"]
    (violation,) = run["violations"]
    assert "a_population_coactivation_cap" in violation
    assert Path(run["trace"]).is_file()


@needs_proofs
def test_cover_asks_for_a_spike_of_every_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The first spike needs the reset and two samples, so three steps do not reach it."""
    status, run = _verify(tmp_path, *_LOOSE, "--formal-mode", "cover", "--formal-depth", "3")
    assert (status, run["verdict"], run["trace"]) == (1, "FAIL", None), run["stdout"]
    assert [violation.partition(" at ")[0] for violation in run["violations"]] == [
        f"unreached cover statement {_NAME}_proof.c_output{output}_spikes" for output in range(2)
    ]
    assert capsys.readouterr().out.splitlines()[-1] == f"  {run['violations'][-1]}"

    status, run = _verify(tmp_path, *_LOOSE, "--formal-mode", "cover", "--formal-depth", "6")
    assert (status, run["verdict"]) == (0, "PASS"), run["stdout"]


@needs_proofs
def test_a_job_without_a_monitor_gives_no_verdict(tmp_path: Path) -> None:
    """The job counts the assertions, so a run that checks nothing does not pass."""
    assert _verify(tmp_path, *_LOOSE)[0] == 0
    bundle = tmp_path / f"{_NAME}_formal_bundle.sv"
    lines = bundle.read_text(encoding="utf-8").splitlines(keepends=True)
    kept = [line for line in lines if not line.startswith(f"    {_NAME}_rate_bound_sva ")]
    assert len(kept) == len(lines) - 1
    bundle.write_text("".join(kept), encoding="utf-8")

    output = proof_run(tmp_path, f"{_NAME}.sby")
    assert "DONE (ERROR, " in output
    assert "selection contains 0 elements instead of the asserted 1" in output


@needs_proofs
def test_a_broken_solver_gives_no_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A solver that ends at once is a fault of the tools, not of the network."""
    program_before(tmp_path / "bin", monkeypatch, "yices-smt2", "#!/bin/sh\nexit 3\n")
    status, run = _verify(tmp_path / "formal", *_LOOSE)
    assert (status, run["status"]) == (1, "no_verdict")
    assert run["verdict"] not in ("PASS", "FAIL")
    assert "violations" not in run
    printed = capsys.readouterr().out.splitlines()
    assert printed[-3:-1] == [
        f"SymbiYosys gave no verdict: returncode={run['returncode']}",
        "  The run ended before the proof did:",
    ]
    assert "ERROR" in printed[-1]


@needs_proofs
def test_a_program_that_cannot_start_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A SymbiYosys whose interpreter is gone ends the command with a message."""
    tools = tmp_path / "bin"
    others = {name: shutil.which(name) for name in ("yosys", "yices-smt2")}
    program_before(tools, monkeypatch, "sby", "#!/nonexistent/python3\n")
    for name, installed in others.items():
        assert installed is not None
        (tools / name).symlink_to(installed)
    monkeypatch.setenv("PATH", str(tools))
    status, run = _verify(tmp_path / "formal", *_LOOSE)
    assert (status, run["status"], run["returncode"]) == (1, "no_verdict", None)
    assert capsys.readouterr().out.splitlines()[-2:] == [
        "SymbiYosys gave no verdict",
        "  sby could not be started: No such file or directory",
    ]


@needs_proofs
def test_a_folder_of_the_user_is_not_replaced(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """SymbiYosys deletes the folder with the name of its job; a foreign one has to stay."""
    foreign = tmp_path / _NAME / "notes.txt"
    foreign.parent.mkdir()
    foreign.write_text("mine\n", encoding="utf-8")
    status, run = _verify(tmp_path, *_LOOSE)
    assert (status, run["status"], run["command"]) == (1, "no_verdict", None)
    assert foreign.read_text(encoding="utf-8") == "mine\n"
    assert capsys.readouterr().out.splitlines()[-1] == (
        f"  It would replace {foreign.parent}, which it has not written."
    )


@pytest.mark.parametrize(("engine", "solver"), [("yices", "yices"), ("z3", "z3")])
def test_missing_tools_are_recorded_and_the_job_is_kept(
    engine: str,
    solver: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Without the tools the command says which ones it needs and claims no proof."""
    empty = tmp_path / "bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    status, run = _verify(tmp_path / "formal", *_LOOSE, "--formal-engine", engine)
    assert (status, run["status"], run["returncode"]) == (0, "tool_unavailable", None)
    assert capsys.readouterr().out.splitlines()[-2:] == [
        "SymbiYosys unavailable: generated .sby but skipped external proof",
        f"  It needs sby, yosys and the solver {solver} on PATH.",
    ]
    job = (tmp_path / "formal" / f"{_NAME}.sby").read_text(encoding="utf-8")
    assert f"\nsmtbmc {engine}\n" in job
