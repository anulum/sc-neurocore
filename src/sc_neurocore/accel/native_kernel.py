# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — optional function of a compiled kernel library

"""Open one exported function of a kernel library that may not be there.

The compiled libraries of the Go and Mojo kernels are built on the host that runs them and are not part of the
package. A missing library, one that this host cannot load and one that lacks the function all leave the lane
unavailable; :meth:`NativeKernel.require` then says which of the three it is and how to build the library. A library
that was built from older sources and has the function is called as it is.
"""

from __future__ import annotations

import ctypes
import shlex
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class NativeKernel:
    """One function of a compiled library, or the reason why it cannot be called.

    Attributes
    ----------
    function : Callable[..., int] | None
        The exported function with its C signature attached; ``None`` when the lane is unavailable.
    absence : str, default=""
        Why the lane is unavailable and how to build the library; empty when it is available.
    cause : Exception | None, default=None
        The error of the loader, when there was one.
    """

    function: Callable[..., int] | None
    absence: str = ""
    cause: Exception | None = None

    @property
    def available(self) -> bool:
        """Whether the function can be called."""
        return self.function is not None

    def require(self) -> Callable[..., int]:
        """Return the function.

        Returns
        -------
        Callable[..., int]
            The exported function; it returns the status of the kernel.

        Raises
        ------
        ImportError
            If the library is missing, cannot be loaded here or lacks the function.
        """
        if self.function is None:
            raise ImportError(self.absence) from self.cause
        return self.function


def open_native_kernel(
    library: Path,
    symbol: str,
    argtypes: Sequence[Any],
    *,
    build: str,
    load: Callable[[str], ctypes.CDLL] = ctypes.CDLL,
    restype: Any = ctypes.c_int64,
) -> NativeKernel:
    """Open ``symbol`` of ``library`` with the given C signature.

    Parameters
    ----------
    library : Path
        The library file beside the wrapper that calls it.
    symbol : str
        Name of the exported function.
    argtypes : Sequence[Any]
        C types of its arguments.
    build : str
        Command that builds the library, run in its folder.
    load : Callable[[str], ctypes.CDLL], default=ctypes.CDLL
        What loads the file.
    restype : Any, default=ctypes.c_int64
        C integer type of the status that the function returns.

    Returns
    -------
    NativeKernel
        The function, or the reason why this host does not have it.
    """
    how = f"Run: cd {shlex.quote(str(library.parent))} && {build}"
    if not library.is_file():
        return NativeKernel(None, f"{library.name} is not built. {how}")
    try:
        function = getattr(load(str(library)), symbol)
    except OSError as error:
        return NativeKernel(None, f"{library.name} cannot be loaded on this host. {how}", error)
    except AttributeError as error:
        return NativeKernel(None, f"{library.name} was built from other sources. {how}", error)
    function.argtypes = list(argtypes)
    function.restype = restype
    return NativeKernel(function)


__all__ = ["NativeKernel", "open_native_kernel"]
