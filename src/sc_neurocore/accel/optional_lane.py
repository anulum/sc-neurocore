# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — kernel of a dispatcher that is opened on its first use

"""Open the kernel of a backend when a dispatcher first asks for it.

A dispatcher that calls its Go, Mojo and Julia kernels itself has one :class:`OptionalLane` for each
of them. Making it opens nothing, so a program that runs on one backend does not load the libraries
of the others. A kernel that this host does not have leaves its lane unavailable, and a call of the
lane says why.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from typing import Generic, TypeVar

Kernel = TypeVar("Kernel")


class OptionalLane(Generic[Kernel]):
    """One backend of a dispatcher.

    An open kernel is kept. An absent one is looked for again on the next call, so that a running
    process finds a library that was built in the meantime.

    Parameters
    ----------
    name : str
        What a refusal calls the kernel, for example ``"Go Poisson library"``.
    open_kernel : Callable[[], Kernel]
        Returns the kernel, or raises an :class:`ImportError` or a :class:`FileNotFoundError` with
        the reason why this host does not have it.
    """

    def __init__(self, name: str, open_kernel: Callable[[], Kernel]) -> None:
        self.name = name
        self._open_kernel = open_kernel
        self._kernel: Kernel | None = None

    @property
    def opened(self) -> Kernel | None:
        """The kernel when it is open; reading this opens nothing."""
        return self._kernel

    def _opened(self) -> Kernel:
        """Return the kernel and open it before its first use."""
        if self._kernel is None:
            self._kernel = self._open_kernel()
        return self._kernel

    def load(self) -> bool:
        """Open the kernel unless it is open.

        Returns
        -------
        bool
            Whether this host has the kernel.
        """
        with suppress(ImportError, FileNotFoundError):
            self._opened()
            return True
        return False

    def require(self) -> Kernel:
        """Return the kernel.

        Returns
        -------
        Kernel
            What ``open_kernel`` returned.

        Raises
        ------
        RuntimeError
            If this host does not have the kernel. The text names the reason, which is also the
            cause of the error.
        """
        try:
            return self._opened()
        except (ImportError, FileNotFoundError) as error:
            raise RuntimeError(f"{self.name} is unavailable. {error}") from error


__all__ = ["OptionalLane"]
