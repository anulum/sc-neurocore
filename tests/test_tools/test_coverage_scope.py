# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The validation document states the scope the coverage gate really has

"""Count a real source tree against real omission patterns and bind the committed document."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest
from coverage.files import GlobMatcher

from tools.coverage_exclusion_ratchet import SOURCE_ROOT_PREFIX as RATCHET_PREFIX
from tools.coverage_scope import (
    BEGIN,
    END,
    SOURCE_ROOT_PREFIX,
    main,
    portable,
    read_scope,
    render,
    replace_block,
    repository_files,
    source_files,
)
from tools.header_year import present_year
from tools.host_limits import time_limit

ROOT = Path(__file__).resolve().parents[2]
CONFIGURATION = (
    "[tool.coverage.run]\n"
    'source_dirs = ["src/pkg"]\n'
    'omit = ["*/heavy/*", "*/pkg/cli.py", "*/absent/*", "*/heavy/big.py"]\n'
)


def _tree(root: Path, configuration: str = CONFIGURATION) -> Path:
    """Create a small package with a measured module, an omitted folder and an omitted file."""
    (root / "src/pkg/heavy").mkdir(parents=True)
    (root / "src/pkg/__pycache__").mkdir()
    (root / "pyproject.toml").write_text(configuration, encoding="utf-8")
    (root / "src/pkg/core.py").write_text("a = 1\nb = 2\nc = 3\n", encoding="utf-8")
    (root / "src/pkg/cli.py").write_text("x = 1\n", encoding="utf-8")
    (root / "src/pkg/heavy/big.py").write_text("y = 1\n" * 10, encoding="utf-8")
    (root / "src/pkg/heavy/small.py").write_text("z = 1\nz = 2\n", encoding="utf-8")
    (root / "src/pkg/__pycache__/core.py").write_text("ignored = 1\n", encoding="utf-8")
    (root / "src/pkg/notes.txt").write_text("not source\n", encoding="utf-8")
    (root / "VALIDATION.md").write_text(
        f"# V\n\n{BEGIN}\nSTALE-BLOCK\n{END}\n\ntail\n", encoding="utf-8"
    )
    return root


def test_scope_counts_files_and_lines_once_however_many_patterns_match(tmp_path: Path) -> None:
    """Totals count an omitted file once; each pattern row counts what it matches.

    Parameters
    ----------
    tmp_path : Path
        Root of the small package.
    """
    scope = read_scope(_tree(tmp_path))
    assert (scope.package, scope.files, scope.lines) == ("src/pkg", 4, 16)
    assert (scope.omitted_files, scope.omitted_lines) == (3, 13)
    assert [(row.pattern, row.files, row.lines) for row in scope.omissions] == [
        ("*/heavy/*", 2, 12),
        ("*/pkg/cli.py", 1, 1),
        ("*/absent/*", 0, 0),
        ("*/heavy/big.py", 1, 10),
    ]
    block = render(scope)
    assert block.startswith(BEGIN) and block.endswith(END)
    assert "applies to 1 of 4 Python files" in block
    assert "(3 of 16 source lines, 18.8 %)" in block
    assert "| `*/heavy/*` | 2 | 12 |" in block


def test_the_tool_writes_the_block_and_then_finds_it_current(tmp_path: Path) -> None:
    """Writing replaces only the block; a later change of the tree is reported.

    Parameters
    ----------
    tmp_path : Path
        Root of the small package.
    """
    root = _tree(tmp_path)
    assert main(["--repo", str(root), "--check"]) == 1
    assert main(["--repo", str(root)]) == 0
    written = (root / "VALIDATION.md").read_text(encoding="utf-8")
    assert written.startswith("# V\n\n" + BEGIN) and written.endswith(END + "\n\ntail\n")
    assert "STALE-BLOCK" not in written
    assert main(["--repo", str(root), "--check"]) == 0
    (root / "src/pkg/heavy/more.py").write_text("w = 1\n", encoding="utf-8")
    assert main(["--repo", str(root), "--check"]) == 1


def test_a_written_block_dates_the_document(tmp_path: Path) -> None:
    """The document names the year of its last change, and a run without a change keeps the year.

    Parameters
    ----------
    tmp_path : Path
        Root of the small package.
    """
    root = _tree(tmp_path)
    document = root / "VALIDATION.md"
    owner = "<!-- © Code 2020–{} Miroslav Šotek. All rights reserved. -->\n\n"
    document.write_text(owner.format(2026) + document.read_text(encoding="utf-8"), encoding="utf-8")
    assert main(["--repo", str(root)]) == 0
    assert document.read_text(encoding="utf-8").startswith(owner.format(present_year()))
    earlier = document.read_text(encoding="utf-8").replace(
        owner.format(present_year()), owner.format(2026)
    )
    document.write_text(earlier, encoding="utf-8")
    assert main(["--repo", str(root)]) == 0
    assert document.read_text(encoding="utf-8") == earlier


@pytest.mark.parametrize("command", [["-m", "tools.coverage_scope"], ["tools/coverage_scope.py"]])
def test_the_tool_runs_as_a_module_and_as_a_script(tmp_path: Path, command: list[str]) -> None:
    """Both forms that the pages and the hook name write the block.

    Parameters
    ----------
    tmp_path : Path
        Root of the small package.
    command : list[str]
        Arguments that start the tool.
    """
    root = _tree(tmp_path)
    for option, expected in (["--check"], 1), ([], 0), (["--check"], 0):
        completed = subprocess.run(
            [sys.executable, *command, "--repo", str(root), *option],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=time_limit(120),
        )
        assert completed.returncode == expected, completed.stderr


def test_checkout_prefix_counts_a_pinned_repository_source(tmp_path: Path) -> None:
    """Count the same pinned path even when the checkout prefix is absent from the name."""
    configuration = (
        '[tool.coverage.run]\nsource_dirs = ["src/pkg"]\nomit = ["*/src/pkg/heavy/small.py"]\n'
    )
    scope = read_scope(_tree(tmp_path, configuration))
    assert (scope.omitted_files, scope.omitted_lines) == (1, 2)
    assert "| `*/src/pkg/heavy/small.py` | 1 | 2 |" in render(scope)


def test_grouped_scope_uses_coverage_path_segments(tmp_path: Path) -> None:
    """Count direct matches without extending the source rule into subdirectories."""
    configuration = (
        '[tool.coverage.run]\nsource_dirs = ["src/pkg"]\n'
        'omit = ["*/src/pkg/[c]*.py", "src/pkg/heavy/small.py"]\n'
    )
    root = _tree(tmp_path, configuration)
    (root / "src/pkg/heavy/core.py").write_text("other = 1\n", encoding="utf-8")
    scope = read_scope(root)
    assert (scope.files, scope.omitted_files, scope.omitted_lines) == (5, 3, 6)
    assert [entry.files for entry in scope.omissions] == [2, 1]


@pytest.mark.parametrize(
    "configuration",
    [
        "[tool.other]\n",
        '[tool.coverage.run]\nsource_dirs = ["a", "b"]\nomit = []\n',
        '[tool.coverage.run]\nsource_dirs = ["src/pkg"]\n',
        '[tool.coverage.run]\nsource_dirs = ["src/pkg"]\nomit = [1]\n',
        '[tool.coverage.run]\nsource_dirs = ["src/empty"]\nomit = []\n',
    ],
)
def test_an_unusable_configuration_is_reported_not_guessed(
    tmp_path: Path, configuration: str
) -> None:
    """A missing source directory or omission list stops the tool with exit status two.

    Parameters
    ----------
    tmp_path : Path
        Root of the small package.
    configuration : str
        Coverage configuration that does not determine a scope.
    """
    root = _tree(tmp_path, configuration)
    with pytest.raises(ValueError):
        read_scope(root)
    assert main(["--repo", str(root)]) == 2


def test_a_document_without_one_ordered_block_is_refused(tmp_path: Path) -> None:
    """No marker, two blocks, reversed markers and a missing document are all refused.

    Parameters
    ----------
    tmp_path : Path
        Root of the small package.
    """
    for document in ("no markers", f"{BEGIN}{END}{BEGIN}{END}", f"{END} text {BEGIN}"):
        with pytest.raises(ValueError):
            replace_block(document, "block")
    root = _tree(tmp_path)
    (root / "VALIDATION.md").unlink()
    assert main(["--repo", str(root), "--check"]) == 2


def test_the_committed_validation_document_states_the_current_scope() -> None:
    """Document each configured omission and keep released Studio modules measured."""
    completed = subprocess.run(
        [sys.executable, "-m", "tools.coverage_scope", "--repo", str(ROOT), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(120),
    )
    assert completed.returncode == 0, completed.stderr
    document = (ROOT / "VALIDATION.md").read_text(encoding="utf-8")
    block = document.split(BEGIN, 1)[1].split(END, 1)[0]
    retained_pattern = (
        "${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/neurons/models/hindmarsh_rose.py"
    )
    assert f"| `{retained_pattern}` |" in block
    for stale in (
        "${SC_NEUROCORE_SOURCE_ROOT-*}/src/sc_neurocore/safety_cert/_vivado_runner.py",
        "drivers/",
        "ccw_bridge",
        "sleep/",
        "| `*/neurons/models/*` |",
        "| `*/studio/*` |",
        "| `*/training/*` |",
        "| `*/conversion/*` |",
        "| `*/src/sc_neurocore/studio/*.py` |",
        "| `*/src/sc_neurocore/studio/[_abcdefghmprst]*.py` |",
    ):
        assert stale not in block
    scope = read_scope(ROOT)
    matcher = GlobMatcher([portable(row.pattern) for row in scope.omissions], "omit")
    studio = ROOT / "src/sc_neurocore/studio"
    retained = ROOT / "src/sc_neurocore/neurons/models/hindmarsh_rose.py"
    assert retained.is_file() and matcher.match(str(retained))
    for source in (
        "model_run_contract.py",
        "api/host_jobs.py",
        "api/host_jobs_schema.py",
        "api/host_job_tasks.py",
        "platform/jobs_ledger.py",
        "platform/jobs_shared_admission.py",
        "platform/analysis_limits.py",
        "progress.py",
        # Measured since the omit contraction of 2026-12-09.
        "network_execution.py",
        "network_graph.py",
        "network_graph_spec.py",
        "network_nir.py",
        "workspace_store.py",
        "workspace_lifecycle.py",
        "api/design.py",
        "api/security.py",
        "platform/identity.py",
        "platform/bootstrap.py",
        "api/project_datasets.py",
        "api/recordings.py",
        "event_recording.py",
        "project_dataset_approval.py",
        "project_dataset_export.py",
        "spike_log_evidence.py",
        "spike_log_recording.py",
        "workspace_datasets.py",
        "platform/recording_archive.py",
        "platform/storage_dataset_approval_configuration.py",
        "platform/storage_spike_log_worker_configuration.py",
        "platform/storage_worker_spawn.py",
        "recording_job.py",
        # Measured since the omit contraction of 2026-12-18.
        "app.py",
    ):
        measured = studio / source
        assert measured.is_file() and not matcher.match(str(measured))
    conversion = ROOT / "src/sc_neurocore/conversion"
    for source in ("ann_to_snn.py", "converted_snn.py", "if_replay.py", "loss_report.py"):
        measured = conversion / source
        assert measured.is_file() and not matcher.match(str(measured))


def test_in_a_work_tree_only_tracked_files_are_counted(tmp_path: Path) -> None:
    """A build product or leftover beside the tracked sources does not change the scope.

    Parameters
    ----------
    tmp_path : Path
        Root of the small package, made a Git work tree for this test.
    """
    root = _tree(tmp_path)
    untracked = read_scope(root)
    subprocess.run(["git", "init", "--quiet", str(root)], check=True, timeout=time_limit(30))
    subprocess.run(
        ["git", "-C", str(root), "add", "src/pkg/core.py", "src/pkg/cli.py", "src/pkg/heavy"],
        check=True,
        timeout=time_limit(30),
    )
    (root / "src/pkg/generated.py").write_text("g = 1\n" * 50, encoding="utf-8")
    tracked = read_scope(root)
    assert (tracked.files, tracked.lines) == (untracked.files, untracked.lines) == (4, 16)
    assert tracked.omissions == untracked.omissions


def test_an_own_work_tree_with_nothing_tracked_counts_no_source(tmp_path: Path) -> None:
    """A repository whose package holds only untracked files has no source, and is refused.

    Parameters
    ----------
    tmp_path : Path
        Root of the small package, made its own Git work tree with nothing added.
    """
    root = _tree(tmp_path)
    subprocess.run(["git", "init", "--quiet", str(root)], check=True, timeout=time_limit(30))
    assert source_files(root, "src/pkg") == []
    with pytest.raises(ValueError, match="holds no Python file"):
        read_scope(root)


def test_a_tree_inside_another_work_tree_counts_its_files(tmp_path: Path) -> None:
    """A source tree that is not a work tree of its own keeps the filesystem count.

    Parameters
    ----------
    tmp_path : Path
        An enclosing Git work tree that holds the small package, untracked, in a subdirectory.
    """
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True, timeout=time_limit(30))
    root = _tree(tmp_path / "nested")
    scope = read_scope(root)
    assert (scope.files, scope.lines) == (4, 16)


def test_inventory_includes_pending_sources_but_not_ignored_environments(tmp_path: Path) -> None:
    """Audit new Python inputs without counting an ignored runtime as package source.

    Parameters
    ----------
    tmp_path : Path
        A Git checkout with Studio sources, a pending module and a local environment.
    """
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True, timeout=time_limit(30))
    studio = tmp_path / "src/sc_neurocore/studio"
    studio.mkdir(parents=True)
    (tmp_path / ".gitignore").write_text(".pixi/\n", encoding="utf-8")
    tracked = studio / "model_simulate.py"
    pending = studio / "model_run_contract.py"
    for source in (tracked, pending):
        source.write_bytes((ROOT / source.relative_to(tmp_path)).read_bytes())
    runtime = studio / ".pixi/envs/default/lib/python3.15"
    runtime.mkdir(parents=True)
    (runtime / "_colorize.py").write_text("lazy from typing import IO\n", encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(tmp_path), "add", str(tracked)], check=True, timeout=time_limit(30)
    )
    assert source_files(tmp_path, "src") == [tracked]
    assert source_files(tmp_path, "src", include_untracked=True) == [pending, tracked]

    # A new ignore rule must never hide a file that is already in the index.
    (tmp_path / ".gitignore").write_text(".pixi/\nmodel_simulate.py\n", encoding="utf-8")
    assert source_files(tmp_path, "src", include_untracked=True) == [pending, tracked]


def test_the_files_of_a_repository_include_what_is_not_python(tmp_path: Path) -> None:
    """Every tracked file is listed, or every file but the caches without a Git work tree."""
    root = _tree(tmp_path)
    package = root / "src/pkg"
    named = ["cli.py", "core.py", "heavy/big.py", "heavy/small.py", "notes.txt"]
    assert repository_files(root, "src/pkg") == [package / name for name in named]

    subprocess.run(["git", "init", "--quiet", str(root)], check=True, timeout=time_limit(30))
    subprocess.run(
        ["git", "-C", str(root), "add", "src/pkg/notes.txt", "src/pkg/core.py"],
        check=True,
        timeout=time_limit(30),
    )
    tracked = [package / "core.py", package / "notes.txt"]
    assert repository_files(root, "src/pkg") == tracked
    assert source_files(root, "src/pkg") == tracked[:1]


def test_the_source_root_variable_is_read_as_a_leading_wildcard(tmp_path: Path) -> None:
    """A rule written with the checkout variable counts the file its rooted form names."""
    assert SOURCE_ROOT_PREFIX == RATCHET_PREFIX
    assert portable(SOURCE_ROOT_PREFIX + "src/pkg/heavy/small.py") == "*/src/pkg/heavy/small.py"
    assert portable("*/heavy/*") == "*/heavy/*"
    for path, lines in (("src/pkg/heavy/small.py", 2), ("src/pkg/kept.py", 3)):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("pass\n" * lines, encoding="utf-8")
    rule = SOURCE_ROOT_PREFIX + "src/pkg/heavy/small.py"
    (tmp_path / "pyproject.toml").write_text(
        f'[tool.coverage.run]\nsource_dirs = ["src/pkg"]\nomit = ["{rule}"]\n', encoding="utf-8"
    )
    scope = read_scope(tmp_path)
    assert (scope.files, scope.omitted_files, scope.omitted_lines) == (2, 1, 2)
    assert [(row.pattern, row.files, row.lines) for row in scope.omissions] == [(rule, 1, 2)]
