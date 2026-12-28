# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — module names of an earlier release that can still be imported

"""Keep names importable that a module has no use for any more."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping


def released_names(
    module: str, names: Mapping[str, tuple[Callable[[], object], str]]
) -> Callable[[str], object]:
    """Return a module ``__getattr__`` that still serves names of an earlier release.

    A name that a module has no use for any more can be imported until the next major release. Each
    access gives a :class:`DeprecationWarning`, and any other name an :class:`AttributeError`. The
    module annotates the names without giving them a value, so that readers and type checkers see
    them::

        logger: logging.Logger
        __getattr__ = released_names(
            __name__, {"logger": (lambda: logging.getLogger(__name__), "Nothing is logged here.")}
        )

    Parameters
    ----------
    module : str
        ``__name__`` of the module.
    names : Mapping[str, tuple[Callable[[], object], str]]
        For each name what makes its value, and a sentence that says why it is not needed or what
        takes its place.

    Returns
    -------
    Callable[[str], object]
        The function that a module calls ``__getattr__``.
    """

    def serve(name: str) -> object:
        if name not in names:
            raise AttributeError(f"module {module!r} has no attribute {name!r}")
        value, reason = names[name]
        warnings.warn(
            f"{module}.{name} is deprecated and will be removed in the next major release. {reason}",
            DeprecationWarning,
            stacklevel=2,
        )
        return value()

    return serve
