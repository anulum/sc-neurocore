# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Removal of finished generations from the compute spool

"""Remove the folder of a generation from the compute spool when nobody needs it.

The API holds a shared lock on the folder of every generation it uses: from its creation,
while the worker runs and its results are sealed, and as long as a stream may read its last
lines. The lock ends with the API's last descriptor, also when the API process dies. The
launcher removes a folder that it can lock for itself and whose worker has stopped. It is the
only party that can: some of the content belongs to the compute identity, the rest to the
API. What an earlier launcher left is found in the same way.

A worker wrote part of the content, and another worker of the same compute identity may still
change it. So every step starts from an open folder, follows no link, and takes one entry. A
folder inside a folder is moved up to the generation and emptied there. That bounds the open
descriptors at any depth, and an interrupted removal continues from what is on the disk.
"""

from __future__ import annotations

import errno
import fcntl
import logging
import os
import re
import secrets
import time
from collections.abc import Callable, Generator
from pathlib import Path

_LOGGER = logging.getLogger(__name__)
_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_JOB = re.compile(r"sj_[0-9a-f]{16}")
_GENERATION = re.compile(r"[0-9a-f]{32}")
#: The spool changed below a step: somebody else removed or added an entry.
_CHANGED = (errno.ENOENT, errno.ENOTEMPTY)
#: A pass that removed no folder is followed by a rest of at least this many times its own work.
#: After any other pass the plain pause is enough: more folders may have come meanwhile, and a
#: launcher that rested for its removals too would fall behind the jobs until the disk is full.
_REST_FACTOR = 20


def generation_is_claimed(generation: int) -> bool:
    """Say whether the API holds the folder of a generation.

    Parameters
    ----------
    generation : int
        Open descriptor of the folder, which no lock uses yet.

    Returns
    -------
    bool
        ``False`` if nobody holds the folder, or if it is being removed.
    """
    try:
        fcntl.flock(generation, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    try:
        fcntl.flock(generation, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    fcntl.flock(generation, fcntl.LOCK_UN)
    return False


def _own_folder(parent: int, name: str) -> int:
    """Open a folder for reading and writing whatever mode its owner gave it."""
    handle = os.open(name, os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=parent)
    try:
        # The path leads to exactly the folder that was opened, not to its present name.
        opened = f"/proc/self/fd/{handle}"
        os.chmod(opened, 0o700)
        return os.open(opened, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    finally:
        os.close(handle)


def _empty(generation: int, name: str) -> Generator[None]:
    """Remove the files of a folder and move its folders up to the generation."""
    folder = _own_folder(generation, name)
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                yield
                try:
                    os.unlink(entry.name, dir_fd=folder)
                except IsADirectoryError:
                    # A folder can be moved only while its owner may write to it.
                    os.close(_own_folder(folder, entry.name))
                    os.rename(
                        entry.name,
                        f".{secrets.token_hex(16)}",
                        src_dir_fd=folder,
                        dst_dir_fd=generation,
                    )
    finally:
        os.close(folder)
    os.rmdir(name, dir_fd=generation)


def _clear(generation: int) -> Generator[None]:
    """Remove everything in the folder of a generation, one entry at a time."""
    remaining = True
    while remaining:
        remaining = False
        with os.scandir(generation) as entries:
            for entry in entries:
                yield
                remaining = True
                try:
                    os.unlink(entry.name, dir_fd=generation)
                except IsADirectoryError:
                    yield from _empty(generation, entry.name)


class SpoolReclaimer:
    """Remove unused generations of one compute spool in short slices of time.

    Parameters
    ----------
    root : Path
        The compute spool.
    owner : int
        The API identity, which owns the folders of the jobs and the generations.
        Everything else in the spool stays untouched.
    running : Callable[[str, str], bool]
        Says whether a worker of a job's generation may still run.
    pause : float
        Seconds between two passes over the spool, at least.
    """

    def __init__(
        self, root: Path, *, owner: int, running: Callable[[str, str], bool], pause: float
    ) -> None:
        self._root = root
        self._owner = owner
        self._running = running
        self._pause = pause
        self._work: Generator[None] | None = None
        self._due = 0.0
        self._spent = 0.0
        self._removed = False
        self._reported: set[str] = set()

    def rest(self, longest: float) -> float:
        """Return how long the service may wait for a request before the next slice.

        Parameters
        ----------
        longest : float
            Seconds that it waits when there is nothing to remove.

        Returns
        -------
        float
            Zero while a pass is unfinished.
        """
        if self._work is not None:
            return 0.0
        return min(longest, max(0.0, self._due - time.monotonic()))

    def advance(self, seconds: float) -> None:
        """Continue the present pass, or begin the next one when it is due.

        Parameters
        ----------
        seconds : float
            Length of the slice. It ends after the step in which the time runs out.
        """
        began = time.monotonic()
        if self._work is None:
            if began < self._due:
                return
            self._work = self._pass()
            self._spent = 0.0
            self._removed = False
        for _ in self._work:
            if time.monotonic() - began >= seconds:
                self._spent += time.monotonic() - began
                return
        self._work = None
        now = time.monotonic()
        looked = 0.0 if self._removed else self._spent + now - began
        self._due = now + max(self._pause, _REST_FACTOR * looked)

    def close(self) -> None:
        """Leave an unfinished pass and close what it holds open."""
        work, self._work = self._work, None
        if work is not None:
            work.close()

    def _pass(self) -> Generator[None]:
        """Try every generation in the spool once."""
        try:
            root = os.open(self._root, _DIRECTORY)
        except OSError as reason:
            self._report("anything", reason)
            return
        self._reported.discard("anything")
        try:
            for job_id in filter(_JOB.fullmatch, os.listdir(root)):
                yield
                yield from self._attempt(job_id, self._job(root, job_id))
        finally:
            os.close(root)

    def _attempt(self, name: str, steps: Generator[None]) -> Generator[None]:
        """Take the steps for one folder; what fails is tried again in the next pass."""
        try:
            yield from steps
        except OSError as reason:
            if reason.errno not in _CHANGED:
                self._report(name, reason)
        else:
            self._reported.discard(name)

    def _report(self, name: str, reason: OSError) -> None:
        """Name a folder that stays, once until it could be removed."""
        if name not in self._reported:
            self._reported.add(name)
            _LOGGER.warning(
                "Studio could not remove %s from the compute spool: %s", name, reason.strerror
            )

    def _owned(self, parent: int, name: str) -> int:
        """Open a folder that belongs to the API."""
        folder = os.open(name, _DIRECTORY, dir_fd=parent)
        if os.fstat(folder).st_uid != self._owner:
            os.close(folder)
            raise PermissionError(errno.EPERM, "it belongs to another account")
        return folder

    def _job(self, root: int, job_id: str) -> Generator[None]:
        """Remove the unused generations of a job, then its folder if nothing is left."""
        job = self._owned(root, job_id)
        try:
            for generation in filter(_GENERATION.fullmatch, os.listdir(job)):
                yield
                yield from self._attempt(
                    f"{job_id}/{generation}", self._generation(job, job_id, generation)
                )
        finally:
            os.close(job)
        os.rmdir(job_id, dir_fd=root)

    def _generation(self, job: int, job_id: str, generation: str) -> Generator[None]:
        """Remove one generation unless its worker runs or the API holds it."""
        if self._running(job_id, generation):
            return
        folder = self._owned(job, generation)
        try:
            try:
                fcntl.flock(folder, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            yield from _clear(folder)
            os.rmdir(generation, dir_fd=job)
            self._removed = True
        finally:
            os.close(folder)


__all__ = ["SpoolReclaimer", "generation_is_claimed"]
