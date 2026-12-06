# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the coverage exclusion ratchet

"""Real Git repositories prove that coverage exclusions can only shrink against a base.

Each test builds a repository in a temporary directory with a ``pyproject.toml``, a
coverage exclusion inventory and a small ``src`` package, commits it as the trusted base,
edits the working tree and runs the ratchet on it with coverage's own parser.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tools import coverage_exclusion_ratchet as ratchet

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "tools" / "coverage_exclusion_ratchet.py"

BASE_INVENTORY: dict[str, Any] = {
    "schema": "sc_neurocore.coverage_exclusions.v1",
    "pragmas": [
        {"path": "src/pkg/mod.py", "function": "f", "code_sha256": "11"},
        {"path": "src/pkg/mod.py", "function": "g", "code_sha256": "22"},
    ],
    "licensed": [{"path": "src/pkg/mod.py", "function": "f", "code_sha256": "11"}],
    "exclude_lines": ["pragma: no cover", "if TYPE_CHECKING:"],
    "omit": ["*/legacy/*"],
}

PYPROJECT = """[tool.coverage.run]
omit = ["*/legacy/*"]

[tool.coverage.report]
exclude_lines = ["pragma: no cover", "if TYPE_CHECKING:"]
"""

MODULE = """from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


def total(values: Sequence[int]) -> int:
    return sum(values)
"""

LEGACY = """def old() -> int:
    return 1
"""


def _git(root: Path, *arguments: str) -> str:
    """Run Git in ``root`` with a fixed identity and return its output."""
    env = os.environ.copy()
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY"):
        env.pop(name, None)
    env.update(
        GIT_AUTHOR_NAME="ratchet test",
        GIT_AUTHOR_EMAIL="ratchet@example.invalid",
        GIT_COMMITTER_NAME="ratchet test",
        GIT_COMMITTER_EMAIL="ratchet@example.invalid",
    )
    result = subprocess.run(
        ["git", "-C", str(root), *arguments], check=True, env=env, capture_output=True, text=True
    )
    return result.stdout


def _put(root: Path, path: str, text: str) -> None:
    """Write ``text`` to ``path`` under ``root``."""
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def _inventory(root: Path, inventory: object) -> None:
    """Write ``inventory`` as the working tree's inventory file."""
    _put(root, ratchet.INVENTORY, json.dumps(inventory, indent=2) + "\n")


def _commit_all(root: Path, message: str) -> None:
    """Stage everything and commit it."""
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", message)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Return a repository whose two commits both carry the base configuration and sources."""
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _put(root, ratchet.PYPROJECT, PYPROJECT)
    _inventory(root, BASE_INVENTORY)
    _put(root, "src/pkg/mod.py", MODULE)
    _put(root, "src/pkg/legacy/old.py", LEGACY)
    _put(root, "src/pkg/data.json", "{}\n")
    _commit_all(root, "base")
    _put(root, "README", "second commit\n")
    _commit_all(root, "second")
    return root


def _check(root: Path, base: str = "HEAD") -> int:
    """Run the ratchet on ``root`` against ``base``."""
    return ratchet.main(["check", "--base", base], root=root)


def _edited(**changes: list[Any]) -> dict[str, Any]:
    """Return a copy of ``BASE_INVENTORY`` with the given lists replaced."""
    inventory: dict[str, Any] = json.loads(json.dumps(BASE_INVENTORY))
    inventory.update(changes)
    return inventory


@pytest.fixture
def two_legacy_files(repo: Path) -> Path:
    """Commit two files covered by the same historical omission."""
    _put(repo, "src/pkg/legacy/kept.py", LEGACY)
    _commit_all(repo, "record retained legacy source")
    return repo


def _replace_omits(root: Path, *paths: str) -> None:
    """Pin the supplied source paths in the run configuration and inventory."""
    rules = [f"*/{path}" for path in paths]
    _put(root, ratchet.PYPROJECT, PYPROJECT.replace('["*/legacy/*"]', json.dumps(rules), 1))
    _inventory(root, _edited(omit=rules))


def test_an_unchanged_tree_passes_and_reports_the_counts(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The base itself adds nothing, and the report names every inventory count."""
    assert _check(repo) == 0
    out = capsys.readouterr().out
    assert "nothing added" in out
    assert "pragmas 2->2, licensed 1->1, exclude_lines 2->2, omit 1->1" in out


def test_removing_inventory_entries_of_every_kind_passes(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Shrinking every inventory list is the direction the ratchet allows."""
    _inventory(
        repo,
        _edited(pragmas=BASE_INVENTORY["pragmas"][:1], licensed=[], exclude_lines=[], omit=[]),
    )
    assert _check(repo) == 0
    assert "pragmas 2->1, licensed 1->0, exclude_lines 2->0, omit 1->0" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("kind", "entry"),
    [
        ("pragmas", {"path": "src/pkg/mod.py", "function": "h", "code_sha256": "33"}),
        ("licensed", {"path": "src/pkg/mod.py", "function": "g", "code_sha256": "22"}),
        ("exclude_lines", "raise NotImplementedError"),
        ("omit", "*/experimental/*"),
    ],
)
def test_adding_an_inventory_entry_of_any_kind_fails_and_names_it(
    repo: Path, capsys: pytest.CaptureFixture[str], kind: str, entry: Any
) -> None:
    """A new pragma, licensed pragma, pattern or omit entry in the inventory is refused."""
    _inventory(repo, _edited(**{kind: [*BASE_INVENTORY[kind], entry]}))
    assert _check(repo) == 1
    out = capsys.readouterr().out
    rendered = entry if isinstance(entry, str) else json.dumps(entry, sort_keys=True)
    assert f"inventory: added {kind} entry {rendered}" in out
    assert "1 exclusion(s) added" in out


def test_a_moved_pragma_counts_as_added(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A pragma whose code digest changed is a different exclusion, so it is refused."""
    moved = [
        BASE_INVENTORY["pragmas"][0],
        {"path": "src/pkg/mod.py", "function": "g", "code_sha256": "99"},
    ]
    _inventory(repo, _edited(pragmas=moved))
    assert _check(repo) == 1
    assert '"code_sha256": "99"' in capsys.readouterr().out


def test_plain_added_code_passes(repo: Path) -> None:
    """Ordinary new code, measured by coverage, is not an exclusion."""
    _put(
        repo,
        "src/pkg/mod.py",
        MODULE + "\n\ndef double(value: int) -> int:\n    return 2 * value\n",
    )
    assert _check(repo) == 0


def test_a_new_pragma_in_the_source_fails(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A new inline pragma excludes new code even when the inventory is left alone."""
    _put(
        repo,
        "src/pkg/mod.py",
        MODULE + "\n\ndef hidden() -> int:  # pragma: no cover\n    return 3\n",
    )
    assert _check(repo) == 1
    out = capsys.readouterr().out
    assert "excluded: src/pkg/mod.py:13 adds excluded code: def hidden() -> int:" in out
    assert "src/pkg/mod.py:14 adds excluded code: return 3" in out


def test_new_code_inside_an_existing_excluded_block_fails(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Growing a block an existing pattern excludes hides the new statement too."""
    _put(
        repo,
        "src/pkg/mod.py",
        MODULE.replace(
            "    from collections.abc import Sequence\n",
            "    from collections.abc import Sequence\n    from pathlib import Path\n",
        ),
    )
    assert _check(repo) == 1
    assert (
        "src/pkg/mod.py:7 adds excluded code: from pathlib import Path" in capsys.readouterr().out
    )


def test_a_new_interior_line_of_an_excluded_multi_line_statement_fails(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An inserted line inside an excluded multi-line statement is excluded code too."""
    base = MODULE.replace(
        "    from collections.abc import Sequence\n",
        '    from collections.abc import Sequence\n    names = (\n        "a",\n    )\n',
    )
    _put(repo, "src/pkg/mod.py", base)
    _commit_all(repo, "multi-line statement in the excluded block")
    _put(repo, "src/pkg/mod.py", base.replace('        "a",\n', '        "a",\n        "b",\n'))
    assert _check(repo) == 1
    assert 'src/pkg/mod.py:9 adds excluded code: "b",' in capsys.readouterr().out


def test_a_comment_inside_an_excluded_block_is_not_code(repo: Path) -> None:
    """Only executable statements count; a comment in an excluded block passes."""
    _put(
        repo,
        "src/pkg/mod.py",
        MODULE.replace(
            "    from collections.abc import Sequence\n",
            "    # typing-only import of the value container\n    from collections.abc import Sequence\n",
        ),
    )
    assert _check(repo) == 0


def test_an_added_line_in_an_omitted_file_fails(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Code added to a file an omit glob excludes is never measured, so it is refused."""
    _put(repo, "src/pkg/legacy/old.py", LEGACY + "\n\ndef older() -> int:\n    return 0\n")
    assert _check(repo) == 1
    assert "omit: src/pkg/legacy/old.py has 4 added line(s) in an omitted file" in (
        capsys.readouterr().out
    )


def test_a_new_file_in_an_omitted_directory_fails(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A tracked new module under an omitted directory is new unmeasured code."""
    _put(repo, "src/pkg/legacy/fresh.py", "def fresh() -> int:\n    return 5\n")
    _git(repo, "add", "src/pkg/legacy/fresh.py")
    assert _check(repo) == 1
    assert "omit: src/pkg/legacy/fresh.py has 2 added line(s) in an omitted file" in (
        capsys.readouterr().out
    )


def test_a_widened_omit_glob_names_every_newly_omitted_file(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A wider glob omits tracked files the base measured, even when no file moves."""
    _put(repo, ratchet.PYPROJECT, PYPROJECT.replace('"*/legacy/*"', '"*/legacy/*", "*/pkg/*"'))
    _inventory(repo, _edited(omit=["*/legacy/*", "*/pkg/*"]))
    assert _check(repo) == 1
    out = capsys.readouterr().out
    assert "inventory: added omit entry */pkg/*" in out
    assert "omit: src/pkg/mod.py is omitted by the candidate's globs, not by base" in out


def test_frozen_literal_rule_readmits_a_live_source_file(two_legacy_files: Path) -> None:
    """Allow a real contraction that brings the corrected file into measurement."""
    root = two_legacy_files
    _replace_omits(root, "src/pkg/legacy/kept.py")
    _put(root, "src/pkg/legacy/old.py", LEGACY.replace("return 1", "return 2"))
    assert _check(root) == 0


def test_a_retained_literal_rule_still_refuses_changed_code(
    two_legacy_files: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify the retained file remains under the added-code check."""
    root = two_legacy_files
    _replace_omits(root, "src/pkg/legacy/kept.py")
    _put(root, "src/pkg/legacy/kept.py", LEGACY.replace("return 1", "return 2"))
    assert _check(root) == 1
    assert (
        "src/pkg/legacy/kept.py has 1 added line(s) in an omitted file" in capsys.readouterr().out
    )


def test_rooted_group_readmits_a_file_and_refuses_future_matches(
    two_legacy_files: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Accept a compact contraction and refuse a later new member immediately."""
    root = two_legacy_files
    _put(root, "src/pkg/legacy/retained.py", LEGACY)
    _commit_all(root, "record the other retained legacy file")
    _replace_omits(root, "src/pkg/legacy/[kr]*.py")
    _put(root, "src/pkg/legacy/old.py", LEGACY.replace("return 1", "return 2"))
    assert _check(root) == 0
    _commit_all(root, "contract the omitted source set")
    path = "src/pkg/legacy/k_future.py"
    _put(root, path, "")
    _git(root, "add", path)
    assert _check(root) == 1
    assert (
        f"omit: {path} is omitted by the candidate's globs, not by base" in capsys.readouterr().out
    )


def test_rooted_group_cannot_cover_previously_measured_sources(
    two_legacy_files: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Refuse a portable compact rule that omits already measured package code."""
    root = two_legacy_files
    _replace_omits(root, "src/pkg/[m]*.py")
    assert _check(root) == 1
    assert "inventory: added omit entry */src/pkg/[m]*.py" in capsys.readouterr().out


def test_replacing_a_glob_without_readmitting_source_is_refused(
    two_legacy_files: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Keep the inventory ratchet strict when the live omitted set is unchanged."""
    root = two_legacy_files
    _replace_omits(root, "src/pkg/legacy/old.py", "src/pkg/legacy/kept.py")
    assert _check(root) == 1
    assert "inventory: added omit entry */src/pkg/legacy/old.py" in capsys.readouterr().out


def test_literal_replacement_cannot_remove_a_previously_measured_source(
    two_legacy_files: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Refuse a smaller omitted set when it drops a formerly measured module."""
    root = two_legacy_files
    _replace_omits(root, "src/pkg/mod.py")
    assert _check(root) == 1
    assert "omit: src/pkg/mod.py is omitted by the candidate's globs, not by base" in (
        capsys.readouterr().out
    )


def test_literal_replacement_cannot_omit_a_new_source(
    two_legacy_files: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Require a retained literal to name source present in the trusted commit."""
    root = two_legacy_files
    path = "src/pkg/legacy/fresh.py"
    _put(root, path, LEGACY)
    _git(root, "add", path)
    _replace_omits(root, path)
    assert _check(root) == 1
    assert f"inventory: added omit entry */{path}" in capsys.readouterr().out


def test_literal_replacement_cannot_pre_omit_an_absent_source(
    two_legacy_files: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Refuse a literal entry for a path absent from the trusted and proposed trees."""
    root = two_legacy_files
    path = "src/pkg/legacy/absent.py"
    _replace_omits(root, "src/pkg/legacy/kept.py", path)
    assert _check(root) == 1
    assert f"inventory: added omit entry */{path}" in capsys.readouterr().out


def test_a_replacement_glob_is_refused_even_when_it_matches_a_git_filename(
    two_legacy_files: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Membership in the Git tree cannot make a wildcard an exact path."""
    root = two_legacy_files
    path = "src/pkg/legacy/ol[d].py"
    _put(root, path, LEGACY)
    _commit_all(root, "record filenames containing coverage glob syntax")
    _replace_omits(root, path)
    assert _check(root) == 1
    assert f"inventory: added omit entry */{path}" in capsys.readouterr().out


def test_a_retained_literal_cannot_resolve_to_a_different_file(
    two_legacy_files: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Refuse a literal that resolves to another omitted file even when scope shrinks."""
    root = two_legacy_files
    path = "src/pkg/legacy/kept.py"
    (root / path).unlink()
    (root / path).symlink_to("old.py")
    _put(root, "src/pkg/legacy/released.py", LEGACY)
    _commit_all(root, "record a historical file alias and another omitted source")
    _replace_omits(root, path)
    assert _check(root) == 1
    assert f"inventory: added omit entry */{path}" in capsys.readouterr().out


def test_an_unrecorded_run_glob_is_refused_even_without_current_matches(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject a new run rule when the recorded inventory omits it."""
    rule = "*/future-package/*"
    _put(repo, ratchet.PYPROJECT, PYPROJECT.replace('["*/legacy/*"]', json.dumps([rule]), 1))
    assert _check(repo) == 1
    assert f"inventory: added omit entry {rule}" in capsys.readouterr().out


def test_a_stale_base_inventory_cannot_authorize_new_literal_rules(
    two_legacy_files: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Require both the trusted and candidate records to describe their actual rules."""
    root = two_legacy_files
    _inventory(root, _edited(omit=[]))
    _commit_all(root, "record a stale base inventory")
    _replace_omits(root, "src/pkg/legacy/kept.py")
    assert _check(root) == 1
    assert "inventory: added omit entry */src/pkg/legacy/kept.py" in capsys.readouterr().out


def test_an_ambiguous_checkout_prefix_is_refused(
    two_legacy_files: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject a pin that would match two distinct live source files."""
    root = two_legacy_files
    _put(root, "src/pkg/archive/src/pkg/legacy/kept.py", LEGACY)
    _commit_all(root, "record both source files in the trusted tree")
    _replace_omits(root, "src/pkg/legacy/kept.py")
    assert _check(root) == 1
    assert "inventory: added omit entry */src/pkg/legacy/kept.py" in capsys.readouterr().out


def test_a_pin_must_use_the_canonical_checkout_locator(
    two_legacy_files: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Refuse a noncanonical separator even when the coverage match is equivalent."""
    root = two_legacy_files
    alias = r"*\src/pkg/legacy/kept.py"
    _put(root, ratchet.PYPROJECT, PYPROJECT.replace('["*/legacy/*"]', json.dumps([alias]), 1))
    _inventory(root, _edited(omit=[alias]))
    assert _check(root) == 1
    assert f"inventory: added omit entry {alias}" in capsys.readouterr().out


def test_a_previously_accepted_pin_cannot_omit_a_new_file(
    two_legacy_files: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Refuse a new matched file immediately, even before it has executable code."""
    root = two_legacy_files
    _replace_omits(root, "src/pkg/legacy/kept.py")
    _commit_all(root, "record the pinned existing path")
    path = "src/pkg/archive/src/pkg/legacy/kept.py"
    _put(root, path, "")
    _git(root, "add", path)
    assert _check(root) == 1
    assert (
        f"omit: {path} is omitted by the candidate's globs, not by base" in capsys.readouterr().out
    )


def test_changes_outside_python_sources_and_pure_deletions_pass(repo: Path) -> None:
    """A non-Python file under src and deleted lines add no excluded code."""
    _put(repo, "src/pkg/data.json", '{"changed": true}\n')
    _put(repo, "src/pkg/mod.py", MODULE.replace("    return sum(values)\n", "    return 0\n"))
    _put(repo, "src/pkg/legacy/old.py", "")
    assert _check(repo) == 0


@pytest.mark.parametrize("base", ["", ratchet.NULL_REVISION])
def test_an_empty_or_null_base_means_the_first_parent(
    repo: Path, capsys: pytest.CaptureFixture[str], base: str
) -> None:
    """GitHub's all-zero ``before`` and an empty value both compare with ``HEAD^``."""
    _inventory(repo, _edited(omit=["*/legacy/*", "*/qat/*"]))
    assert _check(repo, base) == 1
    parent = _git(repo, "rev-parse", "HEAD^").strip()
    assert f"against base {parent[:12]}" in capsys.readouterr().out


def test_a_base_that_is_not_a_commit_is_unusable(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unknown revision exits 2 with the revision named."""
    assert _check(repo, "no-such-revision") == 2
    assert "base revision 'no-such-revision' is not a commit" in capsys.readouterr().err


@pytest.mark.parametrize("missing", [ratchet.INVENTORY, ratchet.PYPROJECT])
def test_a_base_without_an_input_is_unusable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], missing: str
) -> None:
    """A base commit that lacks the inventory or the configuration cannot vouch for anything."""
    root = tmp_path / "partial-history"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    for path, text in (
        (ratchet.PYPROJECT, PYPROJECT),
        (ratchet.INVENTORY, json.dumps(BASE_INVENTORY)),
    ):
        if path != missing:
            _put(root, path, text)
    _put(root, "README", "first\n")
    _commit_all(root, "first")
    _put(root, missing, PYPROJECT if missing == ratchet.PYPROJECT else json.dumps(BASE_INVENTORY))
    assert _check(root) == 2
    assert f"has no {missing}" in capsys.readouterr().err


@pytest.mark.parametrize("missing", [ratchet.INVENTORY, ratchet.PYPROJECT])
def test_a_working_tree_without_an_input_is_unusable(
    repo: Path, capsys: pytest.CaptureFixture[str], missing: str
) -> None:
    """Deleting the inventory or the configuration is not a way to pass."""
    (repo / missing).unlink()
    assert _check(repo) == 2
    assert f"the working tree has no {missing}" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("{not json", "is not valid JSON"),
        ("[]", "is not a JSON object"),
        (
            json.dumps({k: v for k, v in BASE_INVENTORY.items() if k != "omit"}),
            "has no list 'omit'",
        ),
        (
            json.dumps({**BASE_INVENTORY, "exclude_lines": "pragma: no cover"}),
            "has no list 'exclude_lines'",
        ),
        (json.dumps({**BASE_INVENTORY, "pragmas": [7]}), "'pragmas' holds a int"),
    ],
)
def test_a_malformed_candidate_inventory_is_unusable(
    repo: Path, capsys: pytest.CaptureFixture[str], text: str, message: str
) -> None:
    """A candidate inventory that is not the recorded shape exits 2 with the defect named."""
    _put(repo, ratchet.INVENTORY, text)
    assert _check(repo) == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[tool.coverage", "is not valid TOML"),
        ('[tool.coverage.report]\nexclude_lines = ["x"]\n', "has no string list 'omit'"),
        (
            PYPROJECT.replace('["pragma: no cover", "if TYPE_CHECKING:"]', "[1]"),
            "has no string list 'exclude_lines'",
        ),
    ],
)
def test_a_malformed_candidate_configuration_is_unusable(
    repo: Path, capsys: pytest.CaptureFixture[str], text: str, message: str
) -> None:
    """A configuration without both coverage lists exits 2 with the defect named."""
    _put(repo, ratchet.PYPROJECT, text)
    assert _check(repo) == 2
    assert message in capsys.readouterr().err


def test_an_unparsable_changed_source_is_unusable(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A changed source coverage cannot parse exits 2 instead of passing unchecked."""
    _put(repo, "src/pkg/mod.py", MODULE + "\ndef broken(:\n")
    assert _check(repo) == 2
    assert "coverage cannot parse src/pkg/mod.py" in capsys.readouterr().err


def test_a_missing_subcommand_is_a_usage_error(repo: Path) -> None:
    """The command line requires ``check``."""
    with pytest.raises(SystemExit) as raised:
        ratchet.main([], root=repo)
    assert raised.value.code == 2


def test_the_root_option_selects_the_working_tree(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--root`` points a copy of the tool, such as the base's, at the candidate tree."""
    assert ratchet.main(["check", "--base", "HEAD", "--root", str(repo)]) == 0
    assert "omit 1->1" in capsys.readouterr().out


def test_the_command_line_checks_this_repository_against_its_own_head() -> None:
    """Run as a script in this repository, the working tree adds nothing to ``HEAD``."""
    result = subprocess.run(
        [sys.executable, str(TOOL), "check", "--base", "HEAD"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "nothing added against base" in result.stdout


def test_the_default_root_is_this_repository(capsys: pytest.CaptureFixture[str]) -> None:
    """Without ``root`` or ``--root`` the ratchet reads the repository that holds the tool."""
    assert ratchet.main(["check", "--base", "HEAD"]) == 0
    assert "nothing added against base" in capsys.readouterr().out


def test_a_host_without_git_is_unusable(repo: Path, tmp_path: Path) -> None:
    """When no ``git`` executable is on ``PATH`` the ratchet exits 2 instead of passing."""
    empty = tmp_path / "no-tools"
    empty.mkdir()
    env = {key: value for key, value in os.environ.items() if key != "PATH"}
    env["PATH"] = str(empty)
    result = subprocess.run(
        [sys.executable, str(TOOL), "check", "--base", "HEAD", "--root", str(repo)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 2
    assert "git could not run" in result.stderr


def test_a_host_without_coverage_is_unusable(repo: Path) -> None:
    """Without coverage installed the ratchet cannot judge exclusions, so the run fails closed."""
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(TOOL), "check", "--base", "HEAD", "--root", str(repo)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "No module named 'coverage'" in result.stderr
    assert "nothing added" not in result.stdout
