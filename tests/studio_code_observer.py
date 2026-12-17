# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Observe whether a real function's code starts, without replacing it

"""Observe whether a real function's code starts, without replacing it.

A test that must show one step happens before another cannot always see an
artefact of the second: a pure function leaves none. Replacing the function to
record its calls would change what runs. This observer leaves the function in
place and records, through the interpreter's profile hook, each time its own
code object starts, with copies of the named arguments it started with.
"""

from __future__ import annotations

import copy
import sys
import types
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any


@contextmanager
def code_starts(
    function: Callable[..., Any], *, arguments: tuple[str, ...] = ()
) -> Iterator[list[dict[str, Any]]]:
    """Record every start of ``function``'s own code while the block runs.

    The profile hook of the calling thread only records: it never changes a
    value, a return or an exception, and it copies arguments without writing
    the frame. It is refused when another profile hook is already set, and it
    is removed when the block ends, however it ends. Only code that runs in the
    calling thread is observed.

    Parameters
    ----------
    function : callable
        The real function, resolved through the name the product calls it by.
    arguments : tuple of str, optional
        Names of the function's parameters to copy at each start.

    Raises
    ------
    RuntimeError
        When another profile hook is already set.

    Yields
    ------
    list of dict
        One entry per start, mapping each named parameter to a copy of the
        value the code started with; empty when the code never started.
    """
    code: types.CodeType = function.__code__
    starts: list[dict[str, Any]] = []

    def record(frame: types.FrameType, event: str, _argument: object) -> None:
        if event == "call" and frame.f_code is code:
            starts.append({name: copy.deepcopy(frame.f_locals[name]) for name in arguments})

    if sys.getprofile() is not None:
        raise RuntimeError("another profile hook is already set")
    sys.setprofile(record)
    try:
        yield starts
    finally:
        sys.setprofile(None)


__all__ = ["code_starts"]
