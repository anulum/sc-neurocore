# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Lets another actor change the world at a chosen moment of a real call

"""Let another actor act at a chosen moment of a real call, and replace nothing.

Code that reads a file twice has to hold when somebody changes the file in between. Two processes
meet at that moment only by luck. This helper watches the calling thread through the profile hook
of the interpreter and does the change exactly when a named function starts or has returned. The
functions of the product and of the system stay the real ones, and so do their errors.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any


@contextmanager
def another_actor(
    act: Callable[[], object], *, at: Callable[..., Any], after: bool = False, call: int = 1
) -> Iterator[None]:
    """Do ``act`` once, at one call of a function in this thread.

    Parameters
    ----------
    act : callable
        What the other actor does. It is not watched itself.
    at : callable
        A function of Python or a built-in one, resolved through the name the product uses.
    after : bool, default=False
        Act when the call has returned instead of when it starts.
    call : int, default=1
        Which call of the block it is, counted from one.

    Raises
    ------
    AssertionError
        The block ended and the moment never came, so nothing was tested.
    """
    built_in = isinstance(at, types.BuiltinFunctionType)
    moment = ("c_" if built_in else "") + ("return" if after else "call")
    seen = 0

    def watch(frame: types.FrameType, event: str, argument: object) -> None:
        nonlocal seen
        if event != moment or (argument is not at if built_in else frame.f_code is not at.__code__):
            return
        seen += 1
        if seen == call:
            act()

    previous = sys.getprofile()
    sys.setprofile(watch)
    try:
        yield
    finally:
        sys.setprofile(previous)
    assert seen >= call, f"{at.__qualname__} was called {seen} times"


__all__ = ["another_actor"]
