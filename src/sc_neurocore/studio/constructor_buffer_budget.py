# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio catalogue constructor buffer budgets

"""Bound catalogue buffers before simulation or graph allocation."""

from __future__ import annotations

from collections.abc import Mapping

MAX_CONSTRUCTOR_BUFFER_ELEMENTS = 2_000_000

# Each term names the constructor dimension, power and number of buffers.
# Count retained numeric entries, including private state and dense kernels.
_MODEL_BUFFER_TERMS: dict[str, tuple[tuple[str, int, int], ...]] = {
    "AmariNeuralField": (("n", 2, 1), ("n", 1, 2)),
    "ContinuousAttractorNeuron": (("n_units", 2, 1), ("n_units", 1, 1)),
    "HybridLinearAttentionNeuron": (("dim", 1, 1), ("window_size", 1, 1)),
    "LeakyCompeteFireNeuron": (("n_units", 1, 1),),
    "RallCableNeuron": (("n_comp", 1, 1),),
}


def constructor_buffer_elements(model: str, parameters: Mapping[str, float | int | None]) -> int:
    """Count model buffers from the effective numeric constructor parameters.

    Parameters
    ----------
    model : str
        The registered catalogue class name.
    parameters : Mapping[str, float | int | None]
        Resolved constructor values, including defaults. Domain validation of
        dimensions is owned by the model. Negative values require no buffer.

    Returns
    -------
    int
        Retained elements across request-sized arrays, lists and kernels.
    """
    return sum(
        buffers * max(0, int(parameters[field] or 0)) ** power
        for field, power, buffers in _MODEL_BUFFER_TERMS.get(model, ())
    )
