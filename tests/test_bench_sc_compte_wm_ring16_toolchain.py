# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Runs of the program that writes the ring16 receipt

"""Start the program that writes the receipt of the ring16 circuit with the EDA tools of this host.

The receipt used to require every tool under the repository ``.venv/bin``. On ML350 the shared tools come from
``/opt/eda`` once ``/opt/eda/env.sh`` is sourced, so the receipt could not be produced there. A tool is now taken from
``.venv/bin`` when present and otherwise from ``PATH``. Yosys's ABC hangs on a dumb terminal, and the temporary files of
every tool stay inside the folder of the run. The program finds everything below its own repository, which each test
lays out: the program and the proof are copies, every other file is a link to the checkout. On a host without one of the
tools the program has to refuse, and the tests check that in place of the receipt.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.benchmark_program_reports import file_digest, tool_answer
from tests.studio_linked_installation import REPOSITORY
from tools.host_limits import time_limit

PROGRAM = Path("benchmarks/bench_sc_compte_wm_ring16.py")
RECEIPT = Path("benchmarks/results/bench_sc_compte_wm_ring16.json")
CATALOGUE = Path("hdl/formal/catalogue")
TOOLS = ("yosys", "iverilog", "vvp", "sby", "cvc5")
#: The tools that the program finds nowhere on this host, in the order in which it looks for them.
ABSENT = [name for name in TOOLS if shutil.which(name) is None]


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """Lay out a repository with the program and its proof, without an environment of its own."""
    root = tmp_path / "repository"
    for name in ("src", "tests", "tools", "conftest.py", "pyproject.toml"):
        root.mkdir(exist_ok=True)
        (root / name).symlink_to(REPOSITORY / name)
    (root / PROGRAM).parent.mkdir()
    shutil.copyfile(REPOSITORY / PROGRAM, root / PROGRAM)
    (root / CATALOGUE).mkdir(parents=True)
    for source in (REPOSITORY / CATALOGUE).glob("sc_compte_wm_ring16*"):
        shutil.copyfile(source, root / CATALOGUE / source.name)
    return root


def _start(repository: Path, **variables: str) -> subprocess.CompletedProcess[str]:
    """Start the program on a dumb terminal, whose width it is not told."""
    environment = {name: value for name, value in os.environ.items() if name != "COLUMNS"}
    return subprocess.run(
        [sys.executable, "-B", str(repository / PROGRAM)],
        env={**environment, "TERM": "dumb", **variables},
        capture_output=True,
        text=True,
        timeout=time_limit(900),
        check=False,
    )


def _expect_failure(repository: Path, run: subprocess.CompletedProcess[str], sentence: str) -> None:
    """Check that the program ended with an error that holds the sentence, and that it wrote no receipt."""
    assert run.returncode == 1
    assert sentence in run.stderr
    assert not (repository / RECEIPT).exists()


def _without(name: str) -> str:
    """Return the sentence about a tool that is nowhere."""
    return (
        f"RuntimeError: EDA tool {name} is neither in the repository .venv/bin nor on PATH "
        "(on ML350, source /opt/eda/env.sh first)"
    )


def test_the_receipt_says_where_each_tool_came_from(repository: Path, tmp_path: Path) -> None:
    """The copy in ``.venv/bin`` is used before the one on ``PATH``, and no tool leaves a temporary file."""
    temporary, local = tmp_path / "temporary", repository / ".venv/bin"
    temporary.mkdir()
    if ABSENT:
        _expect_failure(repository, _start(repository), _without(ABSENT[0]))
        return
    places = {name: Path(shutil.which(name) or "") for name in TOOLS}
    local.mkdir(parents=True)
    (local / "iverilog").symlink_to(places["iverilog"])
    run = _start(repository, TMPDIR=str(temporary))
    assert (run.returncode, run.stdout, run.stderr) == (0, f"wrote {RECEIPT}\n", "")
    assert list(temporary.iterdir()) == []
    receipt = json.loads((repository / RECEIPT).read_text(encoding="utf-8"))
    toolchain = receipt["toolchain"]
    assert toolchain["custody"] == {
        name: "repository .venv/bin" if name == "iverilog" else str(place.parent)
        for name, place in places.items()
    }
    assert toolchain["yosys"] == tool_answer(["yosys", "-V"], tmp_path)
    assert toolchain["iverilog"] == tool_answer(["iverilog", "-V"], tmp_path)
    assert toolchain["cvc5"] == tool_answer(["cvc5", "--version"], tmp_path)
    assert toolchain["sby"].splitlines()[0] == tool_answer(["sby", "--version"], tmp_path)
    assert set(receipt["source_sha256"]) == {
        str(PROGRAM),
        *(f"{CATALOGUE}/sc_compte_wm_ring16{end}" for end in (".sby", ".v", "_formal.v")),
        "src/sc_neurocore/network/schemas/sc_compte_wm_network.json",
        "tests/test_sc_compte_wm_ring16_rtl.py",
    }
    for source, digest in receipt["source_sha256"].items():
        assert digest == file_digest(repository / source)
    synthesis = receipt["synthesis"]
    assert sum(synthesis["num_cells_by_type"].values()) == synthesis["num_cells"] > 0
    assert (synthesis["num_processes"], synthesis["num_memories"]) == (0, 0)


def test_a_tool_that_is_nowhere_stops_the_program(repository: Path, tmp_path: Path) -> None:
    """The error names the tool and says what to do on the shared host."""
    commands = tmp_path / "commands"
    commands.mkdir()
    for name in TOOLS:
        place = shutil.which(name)
        if place is not None and name != "sby":
            (commands / name).symlink_to(place)
    first = next(name for name in TOOLS if name in {*ABSENT, "sby"})
    _expect_failure(repository, _start(repository, PATH=str(commands)), _without(first))


@pytest.mark.parametrize(
    ("options", "sentence"),
    [
        ("", "RuntimeError: command failed (2): "),
        ("expect fail\n", "RuntimeError: SymbiYosys did not report PASS"),
    ],
    ids=["refuted", "refuted as expected"],
)
def test_a_proof_that_fails_stops_the_program(
    repository: Path, options: str, sentence: str
) -> None:
    """A refuted property gives no receipt, also where the proof file calls the refutation expected."""
    proof = repository / CATALOGUE / "sc_compte_wm_ring16"
    formal, script = proof.with_name(f"{proof.name}_formal.v"), proof.with_suffix(".sby")
    written = "assert(age == 6'd16);"
    text = formal.read_text(encoding="utf-8")
    assert text.count(written) == 1
    formal.write_text(text.replace(written, "assert(age == 6'd15);"), encoding="utf-8")
    text = script.read_text(encoding="utf-8")
    script.write_text(text.replace("depth 20\n", f"depth 20\n{options}"), encoding="utf-8")
    _expect_failure(repository, _start(repository), _without(ABSENT[0]) if ABSENT else sentence)
