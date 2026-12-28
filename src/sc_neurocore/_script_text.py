# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — words and paths of the caller in tool scripts

"""Check a caller's words and paths before a generator writes them into a tool script.

Names that a circuit carries go through :mod:`sc_neurocore.hdl_gen._ident`, which also knows the
reserved words of the hardware languages.
"""

from __future__ import annotations

import re

from sc_neurocore.refusals import AuthoredRefusal

_WORD = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+-]{0,127}")
_PATTERN = re.compile(r"[A-Za-z0-9_*][A-Za-z0-9_.+*-]{0,127}")
_DRIVE = re.compile(r"[A-Za-z]:/")
_PATH_MARKS = frozenset("_./+@-")


class ScriptTextRefused(AuthoredRefusal):
    """Text that a tool script could read as more than the one word it is meant to be."""


def script_word(word: str, context: str) -> str:
    """Return a word for a tool, such as a part number or a net, when it is a single word.

    Parameters
    ----------
    word : str
        One to 128 ASCII letters, digits and the characters ``_ . + -``, not beginning with one of
        the last three.
    context : str
        What the word is, for the message of the refusal.

    Returns
    -------
    str
        The unchanged word.

    Raises
    ------
    ScriptTextRefused
        If the word has another character, so that it could add a command to the script.
    """
    if not _WORD.fullmatch(word):
        raise ScriptTextRefused(
            f"Invalid {context}: {word[:80]!r}. It has 1 to 128 ASCII letters, digits and the "
            "characters _ . + - and begins with none of the last three."
        )
    return word


def script_pattern(pattern: str, context: str) -> str:
    """Return a pattern for names, in which ``*`` stands for any characters, when it is one word.

    Parameters
    ----------
    pattern : str
        A word as for :func:`script_word` that may also hold ``*``.
    context : str
        What the pattern selects, for the message of the refusal.

    Returns
    -------
    str
        The unchanged pattern.

    Raises
    ------
    ScriptTextRefused
        If the pattern has another character, so that it could add a command to the script.
    """
    if not _PATTERN.fullmatch(pattern):
        raise ScriptTextRefused(
            f"Invalid {context}: {pattern[:80]!r}. It has 1 to 128 ASCII letters, digits and the "
            "characters _ . + - * and begins with none of . + -."
        )
    return pattern


def script_path(path: str, context: str, *, root: str = "") -> str:
    """Return a path that Make, Tcl and a shell all read as one plain word.

    Parameters
    ----------
    path : str
        Path with ``/`` between folders; a drive such as ``C:/`` may come first.
    context : str
        What the file is, for the message of the refusal.
    root : str, default=""
        Beginning that the script completes itself, such as ``$PDK_ROOT/``. The path may have it.

    Returns
    -------
    str
        The unchanged path.

    Raises
    ------
    ScriptTextRefused
        If the path is empty, begins like an option or has a blank, a line break or a character
        with a meaning in one of the three languages.
    """
    rest = path[3:] if _DRIVE.match(path) else path.removeprefix(root)
    plain = all(character.isalnum() or character in _PATH_MARKS for character in rest)
    if not rest or rest.startswith("-") or not plain:
        raise ScriptTextRefused(
            f"Invalid {context}: {path[:80]!r}. A path in a tool script has letters, digits and "
            "the characters _ . / + @ - and does not begin with -."
        )
    return path


__all__ = ["ScriptTextRefused", "script_path", "script_pattern", "script_word"]
