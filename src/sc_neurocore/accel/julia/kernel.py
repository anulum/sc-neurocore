# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — optional module of a Julia kernel

"""Start Julia for one kernel on its first call and include the source of the kernel once.

Importing a wrapper does not start Julia. A host without ``juliacall``, or on which Julia does not start, has no
Julia lane: every such failure is an :class:`ImportError`, so that a dispatcher goes on with its next backend.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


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
            If ``juliacall`` is missing or Julia does not start.
        FileNotFoundError
            If the source of the kernel is missing.
        """
        if self._module is None:
            if not self.source.is_file():
                raise FileNotFoundError(f"{self.source.name} is missing at {self.source.parent}")
            try:
                from juliacall import Main
            except Exception as error:  # juliacall reports a failed start with a bare Exception
                raise ImportError(
                    "The Julia backend needs juliacall with a started Julia; install the `julia` extra"
                    if isinstance(error, ImportError)
                    else "Julia did not start. Check the PYTHON_JULIACALL settings"
                ) from error
            Main.include(str(self.source))
            self._module = getattr(Main, self.name)
        return self._module


__all__ = ["JuliaKernel"]
