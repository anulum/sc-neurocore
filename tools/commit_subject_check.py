# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Commit subjects take the Conventional Commits form the project uses

"""Check that commit subjects take the Conventional Commits form the project uses.

A subject is ``type(scope)!: summary``. The scope, in lower case, and the ``!`` of a
breaking change are optional; the types are the Conventional Commits ones and the
project's own ``bench``, ``evidence`` and ``release``. One pattern serves three
places: the ``commit-msg`` hook (``--message-file``), the pre-push range gate of
``tools/preflight.py`` and the hosted check of every pushed or proposed commit
(``--base`` and ``--head``).

A merge commit keeps the subject Git writes for it. In a message file, a ``fixup!``,
``squash!`` or ``amend!`` subject is accepted, because an autosquash folds it away
before the change is pushed; in a range it is refused, because it was not.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import re
import subprocess
import sys

#: The subject form: a known type, an optional lower-case scope, an optional ``!``,
#: then ``": "`` and a summary.
SUBJECT = re.compile(
    r"^(build|chore|ci|docs|feat|fix|perf|refactor|revert|security|style|test|bench|evidence|release)"
    r"(\([a-z0-9][a-z0-9._/,+-]*\))?!?: \S"
)
#: The types :data:`SUBJECT` accepts, in its order, for the refusal message.
TYPES = (
    "build",
    "chore",
    "ci",
    "docs",
    "feat",
    "fix",
    "perf",
    "refactor",
    "revert",
    "security",
    "style",
    "test",
    "bench",
    "evidence",
    "release",
)
#: Subjects of commits an interactive rebase folds into another before a push.
AUTOSQUASH = ("fixup! ", "squash! ", "amend! ")
#: The base Git reports for a push that creates the branch.
NO_COMMIT = "0" * 40


def subject_error(subject: str) -> str | None:
    """Return why a subject does not take the project's form, or None when it does.

    Parameters
    ----------
    subject : str
        The first line of a commit message.

    Returns
    -------
    str | None
        A one-line reason, or None for a well-formed subject.
    """
    if SUBJECT.match(subject):
        return None
    return "expected 'type(scope): summary' with a lower-case scope and a type of " + ", ".join(
        TYPES
    )


def message_subject(text: str) -> str:
    """Return the subject of a commit message as Git will record it.

    Parameters
    ----------
    text : str
        The message file's text, with any comment lines Git strips.

    Returns
    -------
    str
        The first line that is neither blank nor a ``#`` comment; empty when there is none.
    """
    for line in text.splitlines():
        if line.strip() and not line.startswith("#"):
            return line.rstrip()
    return ""


def check_message_file(path: Path) -> list[str]:
    """Check the subject of a commit message file, as the ``commit-msg`` hook receives it.

    Parameters
    ----------
    path : Path
        The message file Git passes to the hook.

    Returns
    -------
    list[str]
        One finding per problem; empty when the subject is well formed.
    """
    subject = message_subject(path.read_text(encoding="utf-8"))
    if subject.startswith(AUTOSQUASH):
        return []
    error = subject_error(subject)
    return [] if error is None else [f"{subject!r}: {error}"]


def _git(*arguments: str) -> str | None:
    """Return the output of a successful Git read, or None when Git fails.

    Parameters
    ----------
    *arguments : str
        Arguments after ``git``.

    Returns
    -------
    str | None
        Standard output, or None on a non-zero exit.
    """
    result = subprocess.run(["git", *arguments], capture_output=True, text=True, check=False)
    return result.stdout if result.returncode == 0 else None


def range_commits(base: str, head: str) -> list[tuple[str, int, str]]:
    """Return the commits a push or a pull request adds, oldest first.

    Parameters
    ----------
    base : str
        The commit the change starts from; empty, all zeros or unknown to this
        clone when the event names none Git can read.
    head : str
        The commit the change ends at.

    Returns
    -------
    list[tuple[str, int, str]]
        Each commit's identifier, parent count and subject. Without a readable
        base only ``head`` itself is returned, so a new branch or a forced push
        still has its tip checked.

    Raises
    ------
    SystemExit
        If Git cannot read the range.
    """
    readable = (
        base not in ("", NO_COMMIT) and _git("cat-file", "-e", f"{base}^{{commit}}") is not None
    )
    if not readable:
        print(f"commit subject: no readable base {base!r}; checking {head} alone", file=sys.stderr)
    selection = [f"{base}..{head}"] if readable else ["-1", head]
    output = _git("log", "--reverse", "--format=%H%x00%P%x00%s", *selection)
    if output is None:
        raise SystemExit(f"git log cannot read {' '.join(selection)}")
    commits = []
    for line in output.splitlines():
        sha, parents, subject = line.split("\0", 2)
        commits.append((sha, len(parents.split()), subject))
    return commits


def check_range(base: str, head: str) -> list[str]:
    """Check the subject of every commit between two commits, merges excepted.

    Parameters
    ----------
    base : str
        The commit the change starts from (see :func:`range_commits`).
    head : str
        The commit the change ends at.

    Returns
    -------
    list[str]
        One finding per malformed subject; empty when every subject is well formed.
    """
    findings = []
    for sha, parents, subject in range_commits(base, head):
        if parents > 1:
            continue
        error = subject_error(subject)
        if error is not None:
            findings.append(f"{sha[:12]} {subject!r}: {error}")
    return findings


def main(argv: Sequence[str] | None = None) -> int:
    """Run the check named on the command line.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command-line arguments; ``sys.argv[1:]`` when omitted.

    Returns
    -------
    int
        0 when every checked subject is well formed, 1 otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--message-file", type=Path, help="commit message file (commit-msg hook)")
    source.add_argument("--head", help="last commit of a pushed or proposed range")
    parser.add_argument("--base", default="", help="commit the range starts from (with --head)")
    args = parser.parse_args(argv)
    if args.message_file is not None:
        findings = check_message_file(args.message_file)
    else:
        findings = check_range(args.base, args.head)
    for finding in findings:
        print(f"commit subject: {finding}", file=sys.stderr)
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
