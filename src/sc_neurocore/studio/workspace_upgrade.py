# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Copy of the projects that were stored before projects had owners

"""Keep the projects of an earlier version as they were, so that a server can go back to it.

Versions before 4.3.0 store no owner and check none. Such a version must never start on a
folder of projects that accounts own. The first start of a server with accounts therefore
copies the projects that carry no record of an owner, before anything else touches them. The
earlier version is started on that copy. A project that has an owner is never copied.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from collections.abc import Iterator
from pathlib import Path

from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.workspace_lock import workspace_lock
from sc_neurocore.studio.workspace_schema import WorkspaceSchemaError, read_document
from sc_neurocore.studio.workspace_store import (
    HEAD_FILE,
    LEGACY_SUFFIX,
    TRASH_DIR,
    WorkspaceStore,
)

#: Folder of the copy inside the project root. No project can have a name that begins with a dot.
COPY_DIR = ".before-project-owners"
#: Folder inside the copy that an earlier version takes as its project root.
COPIED_PROJECTS_DIR = "projects"
#: Digests of the copied files, in the form that ``sha256sum --check`` reads.
CHECKSUM_FILE = "SHA256SUMS"
#: Suffix of a copy that is not complete.
_PARTIAL_SUFFIX = ".partial"
#: Name of the lock that lets one process copy at a time.
_COPY_LOCK = "before-project-owners"


class ProjectCopyRefused(AuthoredRefusal):
    """Raised when the earlier projects cannot be copied, so the server must not start."""


def _names_no_owner(directory: Path) -> bool:
    """Tell whether a stored project was written by a version that recorded no owner."""
    try:
        return "owner" not in read_document(directory / HEAD_FILE)
    except WorkspaceSchemaError:
        return False


def _earlier_projects(store: WorkspaceStore) -> list[Path]:
    """Return the entries of the root that hold work of a version without owners."""
    root = store.root
    entries: list[Path] = []
    for path in sorted(root.iterdir()):
        if path.name.startswith(".") or path.is_symlink():
            continue
        if path.is_dir():
            if _names_no_owner(path):
                entries.append(path)
        elif path.name.endswith(LEGACY_SUFFIX):
            if store.document_to_adopt(path.name.removesuffix(LEGACY_SUFFIX)) is not None:
                entries.append(path)
    trash = root / TRASH_DIR
    if trash.is_dir() and not trash.is_symlink():
        entries.extend(
            path
            for path in sorted(trash.iterdir())
            if path.is_dir() and not path.is_symlink() and _names_no_owner(path)
        )
    return entries


def _files_below(entry: Path) -> Iterator[Path]:
    """Yield the regular files of an entry. A link is neither followed nor copied."""
    if entry.is_file():
        yield entry
        return
    for folder, _, names in os.walk(entry):
        for name in sorted(names):
            path = Path(folder, name)
            if path.is_file() and not path.is_symlink():
                yield path


def _copy_file(source: Path, target: Path) -> str:
    """Copy one file to the disk and return the digest of its bytes."""
    target.parent.mkdir(parents=True, exist_ok=True)
    content = source.read_bytes()
    with target.open("xb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    shutil.copystat(source, target)
    return hashlib.sha256(content).hexdigest()


def _copy(store: WorkspaceStore, entries: list[Path], partial: Path) -> None:
    """Fill a new folder with the entries and the digests of their files."""
    root = store.root
    partial.mkdir(mode=0o700)
    (partial / COPIED_PROJECTS_DIR).mkdir()
    lines: list[str] = []
    for entry in entries:
        for source in _files_below(entry):
            place = Path(COPIED_PROJECTS_DIR, source.relative_to(root))
            lines.append(f"{_copy_file(source, partial / place)}  {place.as_posix()}\n")
    with (partial / CHECKSUM_FILE).open("x", encoding="utf-8") as handle:
        handle.writelines(lines)
        handle.flush()
        os.fsync(handle.fileno())


def keep_projects_before_owners(root: Path) -> Path | None:
    """Copy the projects that a version without owners stored, once.

    Parameters
    ----------
    root : Path
        The project root. It is not created when it does not exist.

    Returns
    -------
    Path | None
        The folder of the copy, made now or by an earlier start. None when the root holds no
        project of such a version.

    Raises
    ------
    ProjectCopyRefused
        If the copy cannot be completed. The projects are unchanged.

    Notes
    -----
    The copy gets its name only when it is complete. An interrupted one is made again at the
    next start.
    """
    kept = root / COPY_DIR
    if kept.is_dir():
        return kept
    if not root.is_dir():
        return None
    store = WorkspaceStore(root=root)
    try:
        if not _earlier_projects(store):
            return None
        with workspace_lock(root, _COPY_LOCK):
            if kept.is_dir():
                return kept
            partial = root / f"{COPY_DIR}{_PARTIAL_SUFFIX}"
            if partial.exists():
                shutil.rmtree(partial)
            try:
                _copy(store, _earlier_projects(store), partial)
                partial.rename(kept)
            finally:
                # On a full disk a half copy would keep the space that the next start needs.
                shutil.rmtree(partial, ignore_errors=True)
    except OSError as exc:
        raise ProjectCopyRefused(
            "The projects stored before projects had owners could not be copied "
            f"({exc.strerror or exc}), so Studio did not start. The projects "
            "are unchanged. Free some space or repair the project folder, then start again."
        ) from None
    return kept


__all__ = [
    "CHECKSUM_FILE",
    "COPIED_PROJECTS_DIR",
    "COPY_DIR",
    "ProjectCopyRefused",
    "keep_projects_before_owners",
]
