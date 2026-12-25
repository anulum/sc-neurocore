# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — First fault of a refused Studio request

"""Name the first wrong field of a request that its schema refuses."""

from __future__ import annotations

from pydantic import ValidationError


def first_fault(error: ValidationError) -> tuple[str, str]:
    """Return the field and the explanation of the first fault of a request.

    Parameters
    ----------
    error : ValidationError
        The refusal of the request by its schema.

    Returns
    -------
    tuple[str, str]
        The dotted place of the fault, which is empty for a fault of the whole request, and
        the text of its rule. The refused value is part of neither.
    """
    first = error.errors(include_url=False, include_context=False, include_input=False)[0]
    place = ".".join(str(part) for part in first["loc"])
    return place, first["msg"].removeprefix("Value error, ")


__all__ = ["first_fault"]
