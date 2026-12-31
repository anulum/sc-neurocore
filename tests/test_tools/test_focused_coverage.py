# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the focused coverage gates

"""The table of the focused gates and the tool that runs them, on a small project of its own."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from tools.ci_workflow_inventory import ci_job, ci_job_workflow_env, ci_workflow_files
from tools.focused_coverage import Gate, main, read_table, run_gate, table_problems
from tools.host_limits import time_limit

ROOT = Path(__file__).resolve().parents[2]
# Lines of the main CI workflow. The figure only falls: new gates go into a table or a script.
CI_WORKFLOW_LINES = 3605
OTHER_WORKFLOW_LINES = 800

_MODULE = '''"""A sign."""


def sign(value: int) -> str:
    """Name the sign of a number."""
    if value < 0:
        return "minus"
    return "plus"
'''
_TESTS = '''"""Cases of the sign."""

import sys

from package.this_module import sign


def test_plus() -> None:
    assert sign(1) == "plus"
'''
_MINUS = """

def test_minus() -> None:
    assert sign(-1) == "minus"
"""
_CHILD = """

def test_minus_in_a_child() -> None:
    import subprocess

    text = "from package.this_module import sign; print(sign(-1))"
    done = subprocess.run([sys.executable, "-c", text], capture_output=True, text=True, check=True)
    assert done.stdout == "minus\\n"
"""
_SETTINGS = """[run]
branch = True
parallel = True
patch = subprocess
include = */package/child.py
"""
_TABLE = """
[[gate]]
name = "Whole"
shard = 1
sources = ["package/whole.py"]
tests = ["tests/test_whole.py"]

[[gate]]
name = "Child process"
shard = 1
settings = "child.coveragerc"
tests = ["tests/test_chi*.py"]

[[gate]]
name = "Half"
shard = 2
sources = ["package/half.py"]
tests = ["tests/test_half.py"]

[[gate]]
name = "Red test"
shard = 2
sources = ["package/whole.py"]
options = ["--strict-markers"]
tests = ["tests/test_red.py::test_red", "tests/test_whole.py"]

[[gate]]
name = "Whole again"
shard = 2
sources = ["package/whole.py"]
tests = ["tests/test_whole.py"]
"""


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Give a project whose modules are measured in full, in half and by a child process."""
    root = tmp_path / "project"
    (root / "package").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "package/__init__.py").write_text("", encoding="utf-8")
    for module, more in (("whole", _MINUS), ("half", ""), ("child", _CHILD)):
        (root / f"package/{module}.py").write_text(_MODULE, encoding="utf-8")
        text = (_TESTS + more).replace("this_module", module)
        (root / f"tests/test_{module}.py").write_text(text, encoding="utf-8")
    red = '"""A red case."""\n\n\ndef test_red() -> None:\n    raise AssertionError\n'
    (root / "tests/test_red.py").write_text(red, encoding="utf-8")
    (root / "child.coveragerc").write_text(_SETTINGS, encoding="utf-8")
    (root / "table.toml").write_text(_TABLE, encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(root))
    return root


def _arguments(project: Path, *more: str) -> list[str]:
    """Return the arguments that point the command to the small project."""
    table = str(project / "table.toml")
    return ["--root", str(project), "--table", table, "--shard-count", "2", *more]


def test_a_shard_is_green_when_every_gate_is_measured_in_full(
    project: Path, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """Each gate keeps data of its own, those of a child process included."""
    assert main(_arguments(project, "--shard", "1", "--work", str(tmp_path / "work"))) == 0
    text = capfd.readouterr().out
    assert text.endswith("2 focused gates in shard 1, 0 red\n")
    assert "::error" not in text
    assert [line for line in text.splitlines() if line.startswith("::group::")] == [
        "::group::Whole",
        "::group::Child process",
    ]
    assert sorted(path.name for path in (tmp_path / "work").iterdir()) == ["child-process", "whole"]


def test_a_red_gate_is_named_and_the_gates_behind_it_run(
    project: Path, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """A missing branch and a red test are told apart, and the last gate still runs."""
    assert main(_arguments(project, "--shard", "2", "--work", str(tmp_path / "work"))) == 1
    lines = capfd.readouterr().out.splitlines()
    assert [line for line in lines if line.startswith("::error")] == [
        "::error title=Focused coverage::Half: its sources are not measured in full",
        "::error title=Focused coverage::Red test: its tests are red",
    ]
    assert "::group::Whole again" in lines
    assert lines[-1] == "3 focused gates in shard 2, 2 red"


def test_a_data_file_that_cannot_be_read_is_red(project: Path, tmp_path: Path) -> None:
    """A lost part of the measurement is told although the rest reaches every line."""
    (work := tmp_path / "work").mkdir()
    (work / ".coverage.lost").write_bytes(b"no database")
    gate = next(gate for gate in read_table(project / "table.toml") if gate.name == "Whole")
    reasons = run_gate(gate, work, project)
    assert "one of its data files cannot be read" in reasons


def test_data_files_that_cannot_be_joined_are_red(project: Path, tmp_path: Path) -> None:
    """Coverage joins nothing when the only separate file is no measurement."""
    (work := tmp_path / "work").mkdir()
    (work / ".coverage.lost").write_bytes(b"no database")
    gate = Gate("None", 1, ("tests/test_red.py",), ("package/half.py",))
    assert run_gate(gate, work, project) == [
        "its tests are red",
        "one of its data files cannot be read",
        "its data files could not be joined",
        "its sources are not measured in full",
    ]


def test_every_row_that_measures_nothing_is_named(project: Path) -> None:
    """A wrong shard, name, path or settings file never passes as a green gate."""
    sound = Gate("Sound", 1, ("tests/test_whole.py",), ("package/whole.py",))
    assert table_problems([sound], 2, project) == []
    assert table_problems([], 2, project) == ["the table holds no gate"]
    wrong = [
        Gate("Same name", 3, ("tests/test_whole.py",), ("package/whole.py",)),
        Gate("same-name", 1, (), ("package/absent*.py",)),
        Gate("Neither", 0, ("tests/test_absent.py::test_case",)),
        Gate("Settings", 2, ("tests/test_whole.py",), settings="absent.coveragerc"),
    ]
    assert table_problems(wrong, 2, project) == [
        "2 rows share the folder same-name",
        "Same name: there is no shard 3 among 2",
        "same-name: names no test",
        "same-name: nothing matches package/absent*.py",
        "Neither: there is no shard 0 among 2",
        "Neither: names neither sources nor settings",
        "Neither: nothing matches tests/test_absent.py",
        "Settings: absent.coveragerc is missing",
    ]


@pytest.mark.parametrize(
    ("row", "reason"),
    [
        ('name = 1\nshard = 1\ntests = ["a"]', "name is no text"),
        ('name = "a"\nshard = 1\ntests = "a"', "tests is no list of texts"),
        ('name = "a"\nshard = 1\ntests = ["a"]\nsources = [1]', "sources is no list of texts"),
        ('name = "a"\nshard = true\ntests = ["a"]', "shard is no whole number"),
        ('name = "a"\ntests = ["a"]', "shard is no whole number"),
        ('name = "a"\nshard = 1', "missing 1 required positional argument: 'tests'"),
        ('name = "a"\nshard = 1\ntests = ["a"]\nfloor = 90', "unexpected keyword argument 'floor'"),
    ],
)
def test_a_row_of_another_form_is_refused(
    project: Path, capsys: pytest.CaptureFixture[str], row: str, reason: str
) -> None:
    """No row is read half, and a floor below 100 has no place in the table.

    Parameters
    ----------
    project : Path
        The small project.
    capsys : pytest.CaptureFixture
        Captured standard error.
    row : str
        Text of the only gate.
    reason : str
        Part of the refusal.
    """
    (project / "table.toml").write_text(f"[[gate]]\n{row}\n", encoding="utf-8")
    assert main(_arguments(project)) == 1
    assert reason in capsys.readouterr().err


def test_a_problem_in_the_table_stops_the_shard(
    project: Path, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """Nothing runs from a table with a wrong row, whichever shard the row belongs to."""
    (project / "tests/test_half.py").unlink()
    work = tmp_path / "work"
    assert main(_arguments(project, "--shard", "1", "--work", str(work))) == 1
    captured = capfd.readouterr()
    assert captured.err == "Half: nothing matches tests/test_half.py\n"
    assert captured.out == "5 focused gates, 1 problems in the table\n"
    assert not work.exists()


def test_the_shard_and_its_folder_belong_together(project: Path) -> None:
    """A shard without a folder for its data is refused before anything runs."""
    with pytest.raises(SystemExit, match="2"):
        main(_arguments(project, "--shard", "1"))


def test_the_command_reads_the_table_of_the_repository() -> None:
    """The script starts by itself, and every row of the repository measures what it says."""
    shards = ci_job_workflow_env("test")["SCN_CI_SHARD_COUNT"]
    done = subprocess.run(
        [sys.executable, str(ROOT / "tools/focused_coverage.py"), "--shard-count", str(shards)],
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(300),
    )
    assert (done.returncode, done.stderr) == (0, "")
    assert done.stdout.endswith("focused gates, 0 problems in the table\n")


def test_every_coverage_shard_runs_its_gates() -> None:
    """The step belongs to each shard of the measured interpreter and follows a red batch too."""
    (step,) = (
        step for step in ci_job("test")["steps"] if "focused_coverage.py" in step.get("run", "")
    )
    assert step["if"] == (
        "${{ !cancelled() && steps.prepared.outcome == 'success' && matrix.coverage }}"
    )
    assert '--shard "${{ matrix.shard-index }}"' in step["run"]
    assert '--shard-count "$SCN_CI_SHARD_COUNT"' in step["run"]
    assert "continue-on-error" not in step


def test_the_models_with_lanes_of_their_own_keep_their_gate() -> None:
    """A gate is not dropped with a row: each of these files is measured with branches."""
    models = "src/sc_neurocore/neurons/models"
    measured = {source for gate in read_table() if not gate.settings for source in gate.sources}
    assert measured >= {
        "src/sc_neurocore/hdc/base.py",
        "src/sc_neurocore/hdc/classifier.py",
        "src/sc_neurocore/studio/platform/evidence_limits.py",
        "src/sc_neurocore/studio/platform/policy*.py",
        f"{models}/glm_neuron.py",
        f"{models}/ih_neuron.py",
        f"{models}/mainen_sejnowski.py",
        f"{models}/nagumo_sato_map_neuron.py",
        f"{models}/nmda_neuron.py",
        f"{models}/persistent_na_neuron.py",
        f"{models}/psn.py",
        f"{models}/sc_adaptive_threshold_map_neuron.py",
        f"{models}/sc_exponential_tc_lif.py",
        f"{models}/sc_leaky_tc_lif.py",
        f"{models}/sc_resetting_psn.py",
        f"{models}/sk_neuron.py",
        f"{models}/tc_lif.py",
        f"{models}/ttype_ca_neuron.py",
    }


def test_the_ci_workflow_only_becomes_shorter() -> None:
    """The recorded length is the real one, so a shorter file lowers the limit at once."""
    (main_workflow,) = ci_workflow_files()
    lengths = {
        path.name: len(path.read_text(encoding="utf-8").splitlines())
        for path in sorted(main_workflow.parent.glob("*.yml"))
    }
    assert lengths.pop(main_workflow.name) == CI_WORKFLOW_LINES
    assert {name: lines for name, lines in lengths.items() if lines > OTHER_WORKFLOW_LINES} == {}
