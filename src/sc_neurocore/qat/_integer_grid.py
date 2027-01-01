# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Integer grids of the quantisers

"""Integer bounds and checked copies, shared by all quantisers of the package."""

from __future__ import annotations

import torch


def integer_bounds(n_bits: int, *, unsigned: bool = False) -> tuple[int, int]:
    """Return the lowest and the highest integer code of a bit width.

    Parameters
    ----------
    n_bits : int
        Bit width from 2 to 24. A ``float32`` number keeps 24 significant bits, so the
        codes of a wider grid could not be told apart.
    unsigned : bool, default=False
        ``True`` for the grid ``[0, 2**n_bits - 1]`` of values that are never negative,
        ``False`` for the signed grid ``[-2**(n_bits-1), 2**(n_bits-1) - 1]``.

    Returns
    -------
    tuple[int, int]
        The inclusive bounds.

    Raises
    ------
    ValueError
        If the width is outside 2 to 24.
    """
    if n_bits < 2:
        raise ValueError(f"n_bits must be >= 2, got {n_bits}")
    if n_bits > 24:
        raise ValueError(f"n_bits must be <= 24, got {n_bits}")
    if unsigned:
        return 0, (1 << n_bits) - 1
    return -(1 << (n_bits - 1)), (1 << (n_bits - 1)) - 1


def finite_copy(values: torch.Tensor) -> torch.Tensor:
    """Return a copy of trained values for an export.

    Parameters
    ----------
    values : torch.Tensor
        Weights or biases of a trained layer.

    Returns
    -------
    torch.Tensor
        The values in memory of their own and outside the graph, so that further
        training does not change the export.

    Raises
    ------
    ValueError
        If a value is not finite.
    """
    if not bool(torch.isfinite(values).all()):
        raise ValueError("only finite values can be exported; the network has diverged")
    return values.detach().clone()
