# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — values that a NIR node may carry into the simulation

"""Refuse a NIR node whose numbers no neuron can compute with.

A value that is not a number runs without a fault and leaves its neuron silent for ever,
an infinite one becomes such a value when it meets a zero, and a leak divides by its time
constant. NIR checks none of this when it reads a file.
"""

from __future__ import annotations

from dataclasses import fields
from typing import Any

import numpy as np

from .refusals import NirRefusal


def require_real_numbers(values: np.ndarray[Any, Any], label: str) -> None:
    """Refuse an array of complex numbers, texts or objects, part of which would be lost.

    Parameters
    ----------
    values : np.ndarray[Any, Any]
        The values of one parameter.
    label : str
        The name of the parameter in the text of the refusal.

    Raises
    ------
    NirRefusal
        The array has another kind than truth values, integers and floats.
    """
    if values.dtype.kind not in "biuf":
        raise NirRefusal(f"{label} has to hold real numbers, not {values.dtype.name}")


def require_usable_parameters(name: str, node: Any) -> None:
    """Refuse a node that holds a value outside the domain of its equation.

    Parameters
    ----------
    name : str
        Name of the node in its graph.
    node : Any
        The ``nir.NIRNode`` as NIR read it.

    Raises
    ------
    NirRefusal
        A parameter holds something else than real numbers, is infinite without being a
        threshold or a time constant, a time constant is not positive, or a delay is
        negative or without end.
    """
    for parameter in fields(node):
        value = getattr(node, parameter.name)
        # Shapes, notes, an optional value left out, and a padding of "same" or "valid".
        if value is None or isinstance(value, (dict, str)):
            continue
        values = np.asarray(value)
        label = f"NIR node {name!r}: {parameter.name}"
        require_real_numbers(values, label)
        if np.isnan(values).any():
            raise NirRefusal(f"{label} holds a value that is not a number")
        if parameter.name.startswith("tau") and (values <= 0).any():
            raise NirRefusal(f"{label} has to be positive, got {values.min()}")
        if parameter.name == "delay" and ((values < 0) | np.isinf(values)).any():
            raise NirRefusal(f"{label} has to be a time from zero on, got {values.tolist()}")
        # Such a neuron never fires or stands still; every other value meets a zero.
        may_be_infinite = parameter.name.startswith("tau") or parameter.name.endswith("threshold")
        if not may_be_infinite and np.isinf(values).any():
            raise NirRefusal(f"{label} holds an infinite value")
