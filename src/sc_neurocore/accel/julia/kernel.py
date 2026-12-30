# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — optional module of a Julia kernel

"""Start Julia for one kernel on its first call and include the source of the kernel once.

A :class:`JuliaKernel` starts nothing when it is made. A host without ``juliacall``, or on which Julia does not start or
does not take the source, has no Julia lane: every such failure is an :class:`ImportError`, so that a dispatcher goes on
with its next backend.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

_failed_start: Exception | None = None


def started_julia() -> tuple[Any, type[Exception]]:
    """Return ``Main`` of Julia and the error type of ``juliacall``.

    ``juliacall`` looks for Julia and runs it each time it is imported after a start that failed. That start is
    therefore remembered, and the process that made it has no Julia lane.

    Returns
    -------
    tuple[Any, type[Exception]]
        ``juliacall.Main`` and ``juliacall.JuliaError``.

    Raises
    ------
    ImportError
        If ``juliacall`` is missing or Julia does not start.
    """
    global _failed_start
    if _failed_start is None:
        try:
            from juliacall import JuliaError, Main

            return Main, JuliaError
        except Exception as error:  # juliacall reports a failed start with a bare Exception
            if isinstance(error, ImportError):
                raise ImportError(
                    "The Julia backend needs juliacall with a started Julia; install the `julia` extra"
                ) from error
            _failed_start = error
    raise ImportError("Julia did not start. Check the PYTHON_JULIACALL settings") from _failed_start


class JuliaKernel:
    """One Julia module that is included into ``Main`` on its first use.

    Parameters
    ----------
    source : Path
        The ``.jl`` file that defines the module.
    module : str
        Name of the module.
    """

    def __init__(self, source: Path, module: str) -> None:
        self.source = source
        self.name = module
        self._module: Any = None

    def require(self) -> Any:
        """Return the Julia module.

        Returns
        -------
        Any
            The module as ``juliacall`` presents it.

        Raises
        ------
        ImportError
            If ``juliacall`` is missing, Julia does not start or it does not take the source.
        FileNotFoundError
            If the source of the kernel is missing.
        """
        if self._module is None:
            if not self.source.is_file():
                raise FileNotFoundError(f"{self.source.name} is missing at {self.source.parent}")
            main, julia_error = started_julia()
            try:
                main.include(str(self.source))
                self._module = getattr(main, self.name)
            except (julia_error, AttributeError) as error:
                raise ImportError(f"{self.source.name} does not load in this Julia") from error
        return self._module

    def run(self, function: str, *arguments: Any) -> Any:
        """Call a function of a module that marks its refusals, and raise them as errors of Python.

        Such a module defines ``is_configuration_error`` and ``is_candidate_error``. The first marks a refused
        argument, the second a state that the recurrence must not reach. An :class:`ImportError` or a
        :class:`FileNotFoundError` comes from :meth:`require`.

        Parameters
        ----------
        function : str
            Name of the function as ``juliacall`` spells it, with ``_b`` for ``!``.
        *arguments : Any
            Its arguments.

        Returns
        -------
        Any
            What the function returns.

        Raises
        ------
        ValueError
            If the module refuses an argument.
        FloatingPointError
            If the recurrence reaches a state out of its range.
        JuliaError
            If the function fails in a way that the module does not mark.
        """
        module = self.require()
        from juliacall import JuliaError

        try:
            return getattr(module, function)(*arguments)
        except JuliaError as error:
            if module.is_configuration_error(error.exception):
                raise ValueError(str(error)) from error
            if module.is_candidate_error(error.exception):
                raise FloatingPointError(str(error)) from error
            raise


@functools.cache
def find_julia_module(source: str, module: str) -> Any:
    """Return the Julia module of a source file, or ``None`` when this process has no lane for it.

    A dispatcher that chooses by itself goes on with its next backend then. The answer is kept, so that a Julia that
    does not start or a source that does not load costs its time once.

    Parameters
    ----------
    source : str
        Path of the ``.jl`` file that defines the module.
    module : str
        Name of the module.

    Returns
    -------
    Any
        The module as ``juliacall`` presents it. ``None`` if ``juliacall`` or the source is missing, Julia does not
        start or it does not take the source.
    """
    try:
        return JuliaKernel(Path(source), module).require()
    except (ImportError, FileNotFoundError):
        return None


__all__ = ["JuliaKernel", "find_julia_module", "started_julia"]
