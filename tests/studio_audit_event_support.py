# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Act at an exact moment between two system calls

"""Let a test change the file system in the instant before a chosen system call.

The interpreter raises an audit event before it makes the call. So the change is a
real one, made at the moment at which another process could make it. Calls without
an audit event, such as a read at an offset, are seen by the profiler of the thread.
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import FrameType


@contextmanager
def before_event(
    event: str,
    matches: Callable[[tuple[object, ...]], bool],
    act: Callable[[], None],
    *,
    times: int = 1,
) -> Iterator[list[int]]:
    """Run ``act`` before the first matching calls that this thread makes.

    Parameters
    ----------
    event : str
        Name of the audit event, such as ``os.mkdir``.
    matches : Callable[[tuple[object, ...]], bool]
        Says from the event's arguments whether this call is meant.
    act : Callable[[], None]
        The change. Events that it raises itself are not looked at.
    times : int, default=1
        How many matching calls it precedes.

    Yields
    ------
    list of int
        One element, the number of changes still to be made.
    """
    here = threading.get_ident()
    left = [times]
    acting: list[bool] = []

    def hook(name: str, arguments: tuple[object, ...]) -> None:
        """Act on a matching call; a hook cannot be removed, so it can be switched off."""
        if left[0] == 0 or acting or name != event or threading.get_ident() != here:
            return
        if matches(arguments):
            left[0] -= 1
            acting.append(True)
            try:
                act()
            finally:
                acting.clear()

    sys.addaudithook(hook)
    try:
        yield left
    finally:
        left[0] = 0


@contextmanager
def before_call(
    function: Callable[..., object],
    act: Callable[[], None],
    *,
    after: Callable[..., object] | None = None,
    times: int = 1,
) -> Iterator[list[int]]:
    """Run ``act`` before the first calls of a built-in function that this thread makes.

    Parameters
    ----------
    function : Callable[..., object]
        A function of the interpreter, such as ``os.pread``. The call itself stays as it is.
    act : Callable[[], None]
        The change. Calls that it makes itself are not looked at.
    after : Callable[..., object] | None, default=None
        Another such function; calls before the first call of this one do not count.
    times : int, default=1
        Before how many calls ``act`` runs.

    Yields
    ------
    list of int
        One element, the number of changes still to be made.
    """
    left = [times]
    acting = [False]
    awaited = [after]
    earlier = sys.getprofile()

    def observe(_frame: FrameType, event: str, called: object) -> None:
        """Act at the moment at which the interpreter is about to call."""
        if acting[0] or not left[0] or event != "c_call":
            return
        if awaited[0] is not None:
            if called is awaited[0]:
                awaited[0] = None
        elif called is function:
            left[0] -= 1
            acting[0] = True
            try:
                act()
            finally:
                acting[0] = False

    sys.setprofile(observe)
    try:
        yield left
    finally:
        sys.setprofile(earlier)
