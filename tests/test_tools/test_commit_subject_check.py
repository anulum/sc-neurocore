# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Commit subjects take the project's Conventional Commits form wherever they are made

"""The commit subject check accepts the project's form, refuses others, and runs at every point a commit passes.

A subject is checked when it is written (the ``commit-msg`` hook of ``.githooks`` and of pre-commit), before it is
pushed (a range gate of ``tools/preflight.py``) and when it reaches the repository (the ``commit-subjects`` job of
``change-review.yml``, beside the dependency review of the same change).
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess

import pytest
import yaml

from tools import commit_subject_check as check
from tools.preflight import range_gates

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "subject",
    [
        "fix(ci): install the documentation baseline's Rust toolchain before the ratchet",
        "build(release): bump SC-NeuroCore to 4.3.0",
        "feat!: drop the legacy bridge",
        "test(studio): measure recording limits",
        "bench(izhikevich2007): measure the five backends again",
        "evidence(readiness): re-record the co-simulation receipts",
        "release: bump SC-NeuroCore to 4.1.0",
        "docs(api/bridge,cli): name every option",
    ],
)
def test_the_project_form_is_accepted(subject: str) -> None:
    """Conventional types, the project's own types, scopes with separators and ``!`` pass.

    Parameters
    ----------
    subject : str
        A well-formed subject.
    """
    assert check.subject_error(subject) is None


@pytest.mark.parametrize(
    "subject",
    [
        "Fix: a capitalised type",
        "fix(CI): an upper-case scope",
        "fix:no space after the colon",
        "fix(ci) no colon",
        "fix(): an empty scope",
        "update the readme",
        "wip",
        "",
        "scratch: FX6 (verification only)",
    ],
)
def test_other_forms_are_refused(subject: str) -> None:
    """Free text, an unknown type, an upper-case or empty scope and a missing separator fail.

    Parameters
    ----------
    subject : str
        A malformed subject.
    """
    error = check.subject_error(subject)
    assert error is not None and "release" in error


def test_the_named_types_are_the_pattern_types() -> None:
    """The refusal message names exactly the types the pattern accepts."""
    alternation = re.match(r"\^\(([a-z|]+)\)", check.SUBJECT.pattern)
    assert alternation is not None
    assert tuple(alternation.group(1).split("|")) == check.TYPES


def test_a_message_file_is_read_as_git_records_it(tmp_path: Path) -> None:
    """Comment and blank lines before the subject are skipped, autosquash subjects pass and others fail.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Holds the message files.
    """
    message = tmp_path / "COMMIT_EDITMSG"
    message.write_text(
        "\n# Please enter the commit message\nfix(ci): pin the runner\n\nBody.\n", encoding="utf-8"
    )
    assert check.check_message_file(message) == []
    assert check.main(["--message-file", str(message)]) == 0
    message.write_text("fixup! fix(ci): pin the runner\n", encoding="utf-8")
    assert check.check_message_file(message) == []
    message.write_text("Pin the runner\n", encoding="utf-8")
    assert len(check.check_message_file(message)) == 1
    assert check.main(["--message-file", str(message)]) == 1


def _commit(repo: Path, subject: str, *parents: str) -> str:
    """Create one empty commit and return its identifier.

    Parameters
    ----------
    repo : pathlib.Path
        The scratch repository.
    subject : str
        The commit subject.
    *parents : str
        Parent commits; none makes a root commit.

    Returns
    -------
    str
        The new commit's identifier.
    """
    tree = subprocess.run(
        ["git", "mktree"], cwd=repo, input="", capture_output=True, text=True, check=True
    ).stdout.strip()
    arguments = [part for parent in parents for part in ("-p", parent)]
    return subprocess.run(
        ["git", "commit-tree", tree, *arguments, "-m", subject],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


@pytest.fixture
def history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Build a scratch history: a base, a good and a bad commit, an autosquash commit and a merge.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The scratch repository.
    monkeypatch : pytest.MonkeyPatch
        Isolates Git from the user's configuration and enters the repository.

    Returns
    -------
    dict of str to str
        Commit identifiers by role.
    """
    for name, value in {
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.invalid",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.invalid",
    }.items():
        monkeypatch.setenv(name, value)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    monkeypatch.chdir(tmp_path)
    base = _commit(tmp_path, "build: the base")
    good = _commit(tmp_path, "fix(ci): a good subject", base)
    bad = _commit(tmp_path, "Update things", good)
    side = _commit(tmp_path, "test: a side commit", base)
    merge = _commit(tmp_path, "Merge branch 'side'", bad, side)
    fixup = _commit(tmp_path, "fixup! fix(ci): a good subject", merge)
    return {"base": base, "good": good, "bad": bad, "side": side, "merge": merge, "fixup": fixup}


def test_a_range_refuses_its_bad_subjects_and_keeps_merges(history: dict[str, str]) -> None:
    """Every commit after the base is checked; the merge keeps Git's subject, an unsquashed fixup fails.

    Parameters
    ----------
    history : dict of str to str
        The scratch history.
    """
    findings = check.check_range(history["base"], history["fixup"])
    assert [finding.split()[0] for finding in findings] == [
        history["bad"][:12],
        history["fixup"][:12],
    ]
    assert check.check_range(history["base"], history["good"]) == []
    assert check.main(["--base", history["base"], "--head", history["good"]]) == 0
    assert check.main(["--base", history["base"], "--head", history["bad"]]) == 1


@pytest.mark.parametrize("base", ["", check.NO_COMMIT, "1" * 40])
def test_without_a_readable_base_the_head_alone_is_checked(
    history: dict[str, str], base: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """A new branch, a missing base or a base this clone lacks still has its tip checked, and says so.

    Parameters
    ----------
    history : dict of str to str
        The scratch history.
    base : str
        A base Git cannot read.
    capsys : pytest.CaptureFixture of str
        Captures the notice.
    """
    assert check.check_range(base, history["good"]) == []
    assert len(check.check_range(base, history["bad"])) == 1
    assert "checking" in capsys.readouterr().err


def test_the_commit_msg_hooks_run_the_check() -> None:
    """The ``.githooks`` hook and the pre-commit ``commit-msg`` hook both pass the message file to the check."""
    hook = (ROOT / ".githooks" / "commit-msg").read_text(encoding="utf-8")
    commands = [line.strip() for line in hook.splitlines() if line.strip().startswith("python ")]
    assert commands == ['python tools/commit_subject_check.py --message-file "$1"']
    assert os.access(ROOT / ".githooks" / "commit-msg", os.X_OK)
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    hooks = {hook["id"]: hook for repo in config["repos"] for hook in repo["hooks"]}
    subject_hook = hooks["conventional-commit-subject"]
    assert subject_hook["stages"] == ["commit-msg"]
    assert subject_hook["entry"] == "python tools/commit_subject_check.py --message-file"


def test_the_push_range_gate_runs_the_check() -> None:
    """The preflight checks every subject of the push range, from the push base to HEAD."""
    gates = dict(range_gates("base0", []))
    assert gates["commit-subjects-range"] == [
        "python",
        "tools/commit_subject_check.py",
        "--base",
        "base0",
        "--head",
        "HEAD",
    ]


def test_the_hosted_review_checks_every_pushed_or_proposed_commit() -> None:
    """Change review runs on push and pull request, never cancels a push, and runs both reviews."""
    workflow = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "change-review.yml").read_text(encoding="utf-8")
    )
    on = workflow.get("on", workflow.get(True))
    assert set(on) == {"push", "pull_request"}
    assert "github.sha" in workflow["concurrency"]["group"]
    subjects = workflow["jobs"]["commit-subjects"]["steps"]
    assert subjects[1]["with"]["fetch-depth"] == 0
    assert 'tools/commit_subject_check.py --base "$base" --head "$HEAD_SHA"' in subjects[-1]["run"]
    review = workflow["jobs"]["dependency-review"]["steps"][-1]
    assert re.fullmatch(r"actions/dependency-review-action@[0-9a-f]{40}", review["uses"])
    assert {"base-ref", "head-ref"} <= set(review["with"])
