# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — shared Julia neuron runtime

"""Shared optional-runtime state for dedicated Julia neuron facades."""

from __future__ import annotations

from contextlib import suppress
from pathlib import Path
from typing import Any

from ..kernel import started_julia

__all__ = [
    "HAS_JULIA_NEURONS",
    "JULIA_ERROR_TYPE",
    "JULIA_MAIN",
    "KERNEL_DIR",
    "is_julia_error",
]

JULIA_MAIN: Any = None
JULIA_ERROR_TYPE: type[BaseException] | None = None
HAS_JULIA_NEURONS = False

# A host without a Julia that starts keeps the three values above.
with suppress(ImportError):
    JULIA_MAIN, JULIA_ERROR_TYPE = started_julia()
    HAS_JULIA_NEURONS = True


KERNEL_DIR = Path(__file__).resolve().parent


def is_julia_error(error: BaseException) -> bool:
    """Return whether ``error`` is the maintained Julia bridge exception."""
    return JULIA_ERROR_TYPE is not None and isinstance(error, JULIA_ERROR_TYPE)
