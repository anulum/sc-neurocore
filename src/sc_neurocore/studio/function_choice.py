# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Names of the function lowerings for modules that load no compiler

"""Name the two ways in which a circuit computes the functions of its equations.

The command line program reads the records of a compile, and those records name
the choice. This module imports nothing of the package, so ``sc-neurocore`` starts
without the compiler and without NumPy.
"""

from __future__ import annotations

from typing import Final

FUNCTION_LOWERINGS: Final = ("lut-v1", "v2")
"""Lookup tables and function units, as the equation compiler names them."""

DEFAULT_FUNCTION_LOWERING: Final = "v2"
"""New catalogue circuits use function units unless the request selects tables."""

__all__ = ["DEFAULT_FUNCTION_LOWERING", "FUNCTION_LOWERINGS"]
