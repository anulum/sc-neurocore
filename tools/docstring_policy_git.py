# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — native Git docstring baseline and changed-source discovery

"""Resolve immutable docstring baselines and complete changed Python cohorts."""

from __future__ import annotations

from collections.abc import Mapping
import json
import os
from pathlib import Path
import re
import subprocess
from typing import cast

from tools.docstring_policy_scope import PolicyError

POLICY_PATH = "docs/docstring_policy.toml"
#: Environment variable naming an explicit local baseline, such as the base of a
#: push, for every check that reads :func:`baseline_commit`. CI refuses it.
BASELINE_VARIABLE = "SC_NEUROCORE_POLICY_BASELINE"
#: Seconds one Git command may take. It takes a second on an idle disk; on a busy one, listing the
#: files of the checkout took 56 seconds, and a limit of 30 refused commits that had no fault.
GIT_SECONDS = 180


def git_bytes(root: Path, *arguments: str) -> bytes:
    """Run a bounded native Git read and reject every unsuccessful completion.

    Parameters
    ----------
    root : Path
        Repository working directory.
    *arguments : str
        Native Git command and its literal arguments.

    Returns
    -------
    bytes
        Successful native standard output, without decoding file contents.

    Raises
    ------
    PolicyError
        If Git cannot run, times out or reports failure.
    """
    env = os.environ.copy()
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY"):
        env.pop(name, None)
    try:
        result = subprocess.run(
            ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", *arguments],
            cwd=root,
            env=env,
            capture_output=True,
            check=False,
            timeout=GIT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise PolicyError("Native Git input could not be read.") from exc
    if result.returncode != 0:
        raise PolicyError("Native Git input could not be read.")
    return result.stdout


def _commit(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", value):
        raise PolicyError("CI baseline must identify an immutable Git commit.")
    if set(value) == {"0"}:
        raise PolicyError("A new ref needs an established documentation baseline.")
    return value


def _object(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise PolicyError("CI event must contain the required object fields.")
    return cast(dict[str, object], value)


def baseline_commit(root: Path, environment: Mapping[str, str]) -> str:
    """Choose local HEAD or the original commit supplied by the actual CI event.

    Parameters
    ----------
    root : Path
        Exact repository root; subdirectories cannot replace the source scope.
    environment : mapping of str to str
        Process environment, including GitHub's event identity when in CI.
        Locally, :data:`BASELINE_VARIABLE` names an explicit baseline instead
        of HEAD, as :func:`explicit_baseline_commit` resolves it.

    Returns
    -------
    str
        Verified available baseline commit, ancestral to the current checkout.

    Raises
    ------
    PolicyError
        If event provenance, repository identity or Git history is unavailable,
        or if :data:`BASELINE_VARIABLE` is set in CI or names no ancestor.
    """
    explicit = environment.get(BASELINE_VARIABLE)
    if explicit is not None:
        return explicit_baseline_commit(root, explicit, environment)
    top = git_bytes(root, "rev-parse", "--show-toplevel").decode("utf-8").strip()
    if Path(top).resolve() != root.resolve():
        raise PolicyError("The policy guard requires the exact repository root.")
    head = _commit(git_bytes(root, "rev-parse", "HEAD^{commit}").decode("ascii").strip())
    if environment.get("GITHUB_ACTIONS") != "true":
        return head
    if _commit(environment.get("GITHUB_SHA")) != head:
        raise PolicyError("CI checkout does not match the triggering commit.")
    event_path = environment.get("GITHUB_EVENT_PATH")
    if not event_path:
        raise PolicyError("CI event provenance is required.")
    try:
        event = _object(json.loads(Path(event_path).read_text(encoding="utf-8")))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise PolicyError("CI event provenance could not be read.") from exc
    name = environment.get("GITHUB_EVENT_NAME")
    if name == "push":
        baseline = _commit(event.get("before"))
        if _commit(event.get("after")) != head:
            raise PolicyError("Push event does not match the current checkout.")
    elif name == "pull_request":
        baseline = _commit(_object(_object(event.get("pull_request")).get("base")).get("sha"))
    elif name == "workflow_dispatch":
        baseline = _commit(git_bytes(root, "rev-parse", "HEAD^1^{commit}").decode("ascii").strip())
    else:
        raise PolicyError("This CI event has no qualified documentation baseline protocol.")
    if baseline == head:
        raise PolicyError("CI candidates cannot use their own policy as the baseline.")
    git_bytes(root, "rev-parse", "--verify", baseline + "^{commit}")
    git_bytes(root, "merge-base", "--is-ancestor", baseline, head)
    return baseline


def explicit_baseline_commit(root: Path, revision: str, environment: Mapping[str, str]) -> str:
    """Resolve an explicit local range baseline, such as the base of a push.

    Parameters
    ----------
    root : Path
        Exact repository root; subdirectories cannot replace the source scope.
    revision : str
        Revision whose policy and tree the candidate is compared with.
    environment : mapping of str to str
        Process environment; hosted CI must use its own event baseline.

    Returns
    -------
    str
        Full commit identifier of ``revision``, an ancestor of the checkout.

    Raises
    ------
    PolicyError
        If the guard runs in CI, the root is not exact, or ``revision`` does not
        name a commit that the checkout descends from.
    """
    if environment.get("GITHUB_ACTIONS") == "true":
        raise PolicyError(
            "An explicit baseline is a local range check; CI uses its event baseline."
        )
    top = git_bytes(root, "rev-parse", "--show-toplevel").decode("utf-8").strip()
    if Path(top).resolve() != root.resolve():
        raise PolicyError("The policy guard requires the exact repository root.")
    if not revision or revision.startswith("-"):
        raise PolicyError("The explicit baseline must name a commit.")
    baseline = _commit(
        git_bytes(root, "rev-parse", "--verify", "--end-of-options", revision + "^{commit}")
        .decode("ascii")
        .strip()
    )
    git_bytes(root, "merge-base", "--is-ancestor", baseline, "HEAD")
    return baseline


def changed_python_paths(root: Path, baseline: str) -> set[str]:
    """Discover the Python files that the commit candidate adds or changes.

    The candidate is the index: what the next commit records, which in CI is
    the checked-out commit itself. Files present only in the working tree, such
    as another contributor's uncommitted work, are not part of the candidate and
    cannot change the verdict; a new module is judged once it is staged.

    Parameters
    ----------
    root : Path
        Validated repository root.
    baseline : str
        Available original Git commit used by the policy comparison.

    Returns
    -------
    set of str
        Repository-relative Python paths, without test or tooling exemptions.

    Raises
    ------
    PolicyError
        If the native index query fails or a path is not valid UTF-8.
    """
    changed = git_bytes(
        root,
        "diff",
        "--cached",
        "--name-only",
        "-z",
        "--diff-filter=ACMRT",
        baseline,
        "--",
        "*.py",
    )
    try:
        return {part.decode("utf-8") for part in changed.split(b"\0") if part}
    except UnicodeError as exc:
        raise PolicyError("Changed source paths must be valid UTF-8.") from exc


def deleted_python_paths(root: Path, baseline: str) -> set[str]:
    """Discover the Python files that the commit candidate deletes.

    A path counts as deleted only when it exists at the baseline commit and is
    absent from the index, so a file removed from the working tree alone still
    counts as present. Renames are not detected: a moved file is a deletion of
    its old path and an addition of its new one, which must then be enrolled.

    Parameters
    ----------
    root : Path
        Validated repository root.
    baseline : str
        Available original Git commit used by the policy comparison.

    Returns
    -------
    set of str
        Repository-relative Python paths that the index no longer holds.

    Raises
    ------
    PolicyError
        If the native index query fails or a path is not valid UTF-8.
    """
    deleted = git_bytes(
        root,
        "diff",
        "--cached",
        "--name-only",
        "-z",
        "--no-renames",
        "--diff-filter=D",
        baseline,
        "--",
        "*.py",
    )
    try:
        return {part.decode("utf-8") for part in deleted.split(b"\0") if part}
    except UnicodeError as exc:
        raise PolicyError("Deleted source paths must be valid UTF-8.") from exc
