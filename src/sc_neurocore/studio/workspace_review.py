# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Review comments bound to immutable workspace revisions

"""Comment on one saved revision of a workspace, and know it is still that revision.

A revision is immutable, so a comment names the revision it is about and the
digest of that revision's state when it was written. Reading the comments
recomputes each revision's digest: a comment whose revision has gone, or whose
revision no longer has the digest it was written against, is marked, never
silently shown as if it still applied. Comments are appended to one line-per-
comment file beside the workspace's revisions and are never rewritten; a reply
names the comment it answers, which must be on the same revision and the same state.

An answer can be lost after the comment was stored. A caller that names its submission
can therefore send it again: the store finds the key and answers with the comment that it
holds, instead of a second one.

The whole file is judged before it is shown and before a comment is appended.
Every line must hold one comment with an id of its own, and a reply must answer
an earlier comment on its revision; otherwise a comment would be shown twice, or
not at all. A damaged file is refused as a whole and kept as it is.
"""

from __future__ import annotations

import json
import math
import re
import secrets
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypeGuard

from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.appended_lines import append_line
from sc_neurocore.studio.workspace_store import WorkspaceStore, state_digest

REVIEW_SCHEMA_VERSION = "studio.workspace-review.v1"
REVIEW_FILE = "review.jsonl"
MAX_COMMENT_CHARS = 4000
_SUBMISSION_KEY = re.compile(r"[A-Za-z0-9-]{16,64}")


class WorkspaceReviewRefused(AuthoredRefusal):
    """An authored explanation of invalid comment text or a reply target."""


class WorkspaceReviewMissing(KeyError):
    """The requested workspace or revision is absent, rather than unreadable."""


class WorkspaceReviewStateChanged(ValueError):
    """The revision does not hold the state any more that the comment is about.

    No save changes a stored revision, but a file can be repaired or replaced by hand.
    """

    def __init__(self, revision: int) -> None:
        super().__init__(
            f"revision {revision} no longer holds the state that this comment is about; open "
            "it again and write a new comment. Nothing was added."
        )

    def to_public_detail(self) -> dict[str, str]:
        """Return the public error detail."""
        return {"error": "workspace_review_state_changed", "reason": str(self)}


class WorkspaceReviewStorageError(RuntimeError):
    """Stored review or revision data cannot support a trustworthy comment.

    Its text names the damaged place and never what is stored there.
    """

    def to_public_detail(self) -> dict[str, str]:
        """Return the public error detail, which holds no path and no stored text."""
        return {
            "error": "workspace_review_damaged",
            "reason": f"{self}. No comment was shown or added, and the file is unchanged.",
        }


class WorkspaceReviewedRevisionUnreadable(WorkspaceReviewStorageError):
    """The revision that a comment is about cannot be read; the comments are intact."""


@dataclass(frozen=True)
class ReviewComment:
    """One comment on one revision."""

    comment_id: str
    revision: int
    state_sha256: str
    author: str
    created_at: float
    body: str
    reply_to: str | None
    submission_key: str | None = None

    def public(self) -> dict[str, Any]:
        """Return the comment without the key of its submission, which is its author's own."""
        fields = asdict(self)
        del fields["submission_key"]
        return fields


def _path(store: WorkspaceStore, name: str) -> Path:
    """Locate the append-only review file beside its workspace revisions."""
    return store.workspace_dir(name) / REVIEW_FILE


def _names_submission(key: object) -> TypeGuard[str]:
    """Tell whether ``key`` is one that a submission can have."""
    return isinstance(key, str) and _SUBMISSION_KEY.fullmatch(key) is not None


def _read_comment(line: str, number: int) -> ReviewComment:
    """Validate persisted fields before they become a public review record."""
    invalid = f"line {number} of {REVIEW_FILE} holds no complete comment"
    try:
        record: object = json.loads(line)
    except (ValueError, RecursionError) as exc:
        raise WorkspaceReviewStorageError(invalid) from exc
    if not isinstance(record, dict):
        raise WorkspaceReviewStorageError(invalid)
    comment_id: object = record.get("comment_id")
    revision: object = record.get("revision")
    digest: object = record.get("state_sha256")
    author: object = record.get("author")
    created_at: object = record.get("created_at")
    body: object = record.get("body")
    reply_to: object = record.get("reply_to")
    submission_key: object = record.get("submission_key")
    if (
        not isinstance(comment_id, str)
        or not comment_id
        or not isinstance(revision, int)
        or isinstance(revision, bool)
        or revision < 1
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(char not in "0123456789abcdef" for char in digest)
        or not isinstance(author, str)
        or not isinstance(created_at, (int, float))
        or isinstance(created_at, bool)
        or not math.isfinite(created_at)
        or not isinstance(body, str)
        or not body.strip()
        or len(body) > MAX_COMMENT_CHARS
        or (reply_to is not None and not isinstance(reply_to, str))
        or "reply_to" not in record
        or (submission_key is not None and not _names_submission(submission_key))
    ):
        raise WorkspaceReviewStorageError(invalid)
    try:
        for text in (comment_id, author, body, reply_to or ""):
            text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise WorkspaceReviewStorageError(invalid) from exc
    return ReviewComment(
        comment_id, revision, digest, author, float(created_at), body, reply_to, submission_key
    )


def _read(store: WorkspaceStore, name: str) -> list[ReviewComment]:
    """Read and judge the LF-delimited review records, treating a missing file as empty."""
    path = _path(store, name)
    comments: list[ReviewComment] = []
    revisions: dict[str, int] = {}
    try:
        with path.open(encoding="utf-8", newline="\n") as handle:
            for number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                comment = _read_comment(line, number)
                if comment.comment_id in revisions:
                    raise WorkspaceReviewStorageError(
                        f"line {number} of {REVIEW_FILE} repeats the id of an earlier comment"
                    )
                if (
                    comment.reply_to is not None
                    and revisions.get(comment.reply_to) != comment.revision
                ):
                    raise WorkspaceReviewStorageError(
                        f"line {number} of {REVIEW_FILE} answers no earlier comment on its revision"
                    )
                revisions[comment.comment_id] = comment.revision
                comments.append(comment)
    except FileNotFoundError:
        return []
    except (OSError, UnicodeError) as exc:
        raise WorkspaceReviewStorageError(f"{REVIEW_FILE} cannot be read") from exc
    return comments


def _unreadable_revision(revision: int) -> str:
    return f"revision {revision}, which the review is about, cannot be read"


def _already_stored(
    comments: list[ReviewComment],
    author: str,
    submission_key: str | None,
    said: tuple[int, str | None, str],
    state_sha256: str | None,
) -> ReviewComment | None:
    """Find the comment that this submission stored before, and refuse its key for another one."""
    if submission_key is None:
        return None
    if not _names_submission(submission_key):
        raise WorkspaceReviewRefused(
            "a submission key has 16 to 64 letters, digits and hyphens, such as a UUID"
        )
    for comment in comments:
        if (comment.author, comment.submission_key) != (author, submission_key):
            continue
        same = (comment.revision, comment.reply_to, comment.body) == said
        if not same or state_sha256 not in (None, comment.state_sha256):
            raise WorkspaceReviewRefused(
                "this submission key belongs to another comment of yours, which is stored; send "
                "a new comment with a new key"
            )
        return comment
    return None


def add_comment(
    store: WorkspaceStore,
    name: str,
    revision: int,
    *,
    author: str,
    body: str,
    reply_to: str | None = None,
    project_id: str | None = None,
    state_sha256: str | None = None,
    submission_key: str | None = None,
) -> ReviewComment:
    """Append a comment on ``name`` at ``revision``, or return the one this submission stored.

    Parameters
    ----------
    store : WorkspaceStore
        Store holding the workspace.
    name : str
        Workspace name.
    revision : int
        Number of the revision that the comment is about.
    author : str
        Principal who wrote the comment.
    body : str
        Text of the comment; blanks around it are dropped.
    reply_to : str | None, default=None
        Id of the comment that this one answers.
    project_id : str | None, default=None
        The project that the author read; None takes whatever has the name now.
    state_sha256 : str | None, default=None
        Digest of the state that the author read, as the history reports it. None does not
        compare it.
    submission_key : str | None, default=None
        Name of this submission, chosen by the caller for one intent and kept for a retry.
        If the author stored this comment under it before, that comment is returned and
        nothing is added, also when the revision is gone since. It has 16 to 64 ASCII
        letters, digits and hyphens, such as a UUID. None adds a comment every time.

    Returns
    -------
    ReviewComment
        The stored comment.

    Raises
    ------
    WorkspaceReviewMissing
        The workspace or the revision does not exist.
    WorkspaceReviewRefused
        The body is empty or longer than :data:`MAX_COMMENT_CHARS`, comment
        text or author is not UTF-8, the reply is not on the same revision, or
        ``submission_key`` is malformed or belongs to another comment of the author.
    WorkspaceReviewStateChanged
        The revision holds another state than ``state_sha256``, or than the comment that
        this one answers was written about.
    WorkspaceReviewedRevisionUnreadable
        The revision cannot be read; nothing is appended.

    Notes
    -----
    A called function raises ``WorkspaceReplaced``: the name does not hold the project
    ``project_id`` any more.

    A called function raises ``WorkspaceReviewStorageError``: the stored comments are damaged;
    nothing is appended.

    A called function raises ``OSError``: the comment could not be stored; the file is as it was
    before.
    """
    text = body.strip()
    if not text or len(text) > MAX_COMMENT_CHARS:
        raise WorkspaceReviewRefused(f"a comment holds 1 to {MAX_COMMENT_CHARS} characters")
    try:
        text.encode("utf-8")
        author.encode("utf-8")
    except UnicodeEncodeError:
        raise WorkspaceReviewRefused("comment text and author must be valid UTF-8") from None
    if not store.exists(name):
        raise WorkspaceReviewMissing(name)
    with store.lock(name):
        store.require_project(name, project_id)
        comments = _read(store, name)
        stored = _already_stored(
            comments, author, submission_key, (revision, reply_to, text), state_sha256
        )
        if stored is not None:
            return stored
        try:
            document = store.load(name, revision=revision)
            digest = state_digest(document.get("state") or {})
        except KeyError as exc:
            raise WorkspaceReviewMissing(name) from exc
        except (ValueError, TypeError, OverflowError) as exc:
            raise WorkspaceReviewedRevisionUnreadable(_unreadable_revision(revision)) from exc
        about = [] if state_sha256 is None else [state_sha256]
        answered = {
            comment.comment_id: comment.state_sha256
            for comment in comments
            if comment.revision == revision
        }
        if reply_to is not None:
            if reply_to not in answered:
                display_id = reply_to.encode("utf-8", errors="backslashreplace").decode("utf-8")
                raise WorkspaceReviewRefused(
                    f"{display_id} is not a comment on revision {revision}"
                )
            about.append(answered[reply_to])
        if any(state != digest for state in about):
            raise WorkspaceReviewStateChanged(revision)
        comment = ReviewComment(
            comment_id=secrets.token_hex(8),
            revision=revision,
            state_sha256=digest,
            author=author,
            created_at=store.now(),
            body=text,
            reply_to=reply_to,
            submission_key=submission_key,
        )
        record = comment.public() if submission_key is None else asdict(comment)
        line = json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False)
        append_line(_path(store, name), line.encode())
    return comment


def list_comments(
    store: WorkspaceStore, name: str, *, revision: int | None = None
) -> dict[str, Any]:
    """Return a workspace's comments, each checked against its revision, and its ``project_id``.

    Parameters
    ----------
    store : WorkspaceStore
        The workspaces.
    name : str
        Name of the workspace.
    revision : int | None, default=None
        Only the comments on this revision; all without it.

    Returns
    -------
    dict[str, Any]
        The comments and the identity of the project.

    Raises
    ------
    WorkspaceReviewMissing
        The workspace does not exist.
    WorkspaceReviewedRevisionUnreadable
        A revision that a comment is about cannot be read.

    Notes
    -----
    A called function raises ``WorkspaceReviewStorageError``: the stored comments are damaged.
    """
    if not store.exists(name):
        raise WorkspaceReviewMissing(name)
    with store.lock(name):
        project_id = store.project_id(name)
        digests: dict[int, str | None] = {}
        entries: list[dict[str, Any]] = []
        for comment in _read(store, name):
            if revision is not None and comment.revision != revision:
                continue
            if comment.revision not in digests:
                try:
                    document = store.load(name, revision=comment.revision)
                    digests[comment.revision] = state_digest(document.get("state") or {})
                except KeyError:
                    digests[comment.revision] = None
                except (ValueError, TypeError, OverflowError) as exc:
                    raise WorkspaceReviewedRevisionUnreadable(
                        _unreadable_revision(comment.revision)
                    ) from exc
            current = digests[comment.revision]
            entries.append(
                {
                    **comment.public(),
                    "revision_status": (
                        "missing"
                        if current is None
                        else "matches"
                        if current == comment.state_sha256
                        else "changed"
                    ),
                }
            )
    return {
        "schema_version": REVIEW_SCHEMA_VERSION,
        "workspace": name,
        "project_id": project_id,
        "comments": entries,
    }


__all__ = [
    "MAX_COMMENT_CHARS",
    "REVIEW_FILE",
    "REVIEW_SCHEMA_VERSION",
    "ReviewComment",
    "WorkspaceReviewMissing",
    "WorkspaceReviewRefused",
    "WorkspaceReviewStateChanged",
    "WorkspaceReviewStorageError",
    "WorkspaceReviewedRevisionUnreadable",
    "add_comment",
    "list_comments",
]
