# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — words of a network and what they lose

"""Every value of a network becomes the nearest word, or the caller is told what became of it."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from sc_neurocore.compiler.equation_compiler import Q88
from sc_neurocore.nir_bridge.neuron_graph import ConnectionSpec, NeuronGraph, NeuronSpec
from sc_neurocore.nir_bridge.quantise_params import quantise_graph
from sc_neurocore.nir_bridge.refusals import NirRefusal

Q = Q88(data_width=16, fraction=8)


def _graph(dt: float = 1.0, tau: float = 2.0, **connection: Any) -> NeuronGraph:
    """Return one population of two neurons behind one external connection."""
    values: dict[str, Any] = {"weights": np.ones((2, 1)), **connection}
    return NeuronGraph(
        populations=[NeuronSpec("cells", "lif", 2, {"tau": np.array([2.0, tau])}, dt)],
        connections=[ConnectionSpec("stim", "cells", **values)],
        input_pop="stim",
        output_pop="cells",
        dt=dt,
    )


@given(value=st.floats(-128.0, 127.99609375))
def test_a_value_inside_the_format_becomes_the_nearest_word(value: float) -> None:
    """The word lies within half a step of the value and nothing is reported."""
    quantised = quantise_graph(_graph(weights=np.array([[value], [0.0]])), Q)
    word = int(quantised.connections[0].weights[0, 0])
    assert abs(word - value * 256) <= 0.5
    assert quantised.warnings == []


def test_values_outside_the_format_are_clamped_and_counted() -> None:
    """Each end of the format has its own report."""
    quantised = quantise_graph(_graph(weights=np.array([[128.0, -128.0], [1e9, -129.0]])), Q)
    assert quantised.connections[0].weights.tolist() == [[32767, -32768], [32767, -32768]]
    assert quantised.warnings == [
        "Overflow: 2/4 values in 'weights[stim→cells]' clamped to Q8.8 max=127.9961",
        "Underflow: 1/4 values in 'weights[stim→cells]' clamped to Q8.8 min=-128.0000",
    ]


def test_words_without_a_sign_end_at_zero() -> None:
    """The unsigned format holds twice as much and nothing below zero."""
    unsigned = Q88(data_width=16, fraction=8, signed=False)
    quantised = quantise_graph(_graph(weights=np.array([[-1.0, 255.0]] * 2)), unsigned)
    assert quantised.connections[0].weights.tolist() == [[0, 65280]] * 2
    assert len(quantised.warnings) == 1


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"weights": np.array([[1.0], [np.nan]])}, "'weights[stim→cells]' holds nan"),
        ({"weights": np.array([[-np.inf], [np.nan]])}, "'weights[stim→cells]' holds -inf"),
        ({"bias": np.array([np.inf, 0.0])}, "'bias[stim→cells]' holds inf"),
        ({"source_threshold": np.array([np.nan])}, "'source_threshold[stim→cells]' holds nan"),
        (
            {"destination_threshold": np.array([0, np.inf])},
            "'destination_threshold[stim→cells]' holds inf",
        ),
        ({"tau": np.inf}, "'cells.tau' holds inf"),
    ],
)
def test_a_value_without_a_word_is_named(change: dict[str, Any], reason: str) -> None:
    """The fault of a conversion named neither the connection nor the parameter."""
    with pytest.raises(NirRefusal) as refused:
        quantise_graph(_graph(**change), Q)
    assert str(refused.value) == f"{reason}, which is no finite number"


@pytest.mark.parametrize(
    ("weights", "kind"),
    [(np.array([[0.5 + 2j], [1.0]]), "complex128"), (np.array([["0.5"], ["0"]]), "str96")],
)
def test_a_weight_that_is_no_real_number_is_refused(weights: Any, kind: str) -> None:
    """The circuit had the real part of the one and the number in the other."""
    with pytest.raises(NirRefusal) as refused:
        quantise_graph(_graph(weights=weights), Q)
    assert str(refused.value) == f"'weights[stim→cells]' has to hold real numbers, not {kind}"


@pytest.mark.parametrize("dt", [float("nan"), float("inf")])
def test_a_step_without_a_length_is_refused(dt: float) -> None:
    """The step is read before the parameters."""
    with pytest.raises(NirRefusal, match=f"^dt has to be a finite number, got {dt}$"):
        quantise_graph(_graph(dt=dt), Q)


def test_a_step_below_the_format_is_reported() -> None:
    """All dynamics would stand still; a graph without a step has none to lose."""
    assert quantise_graph(_graph(dt=0.001), Q).warnings == [
        "CRITICAL: dt=0.001 underflows to 0 in Q8.8. Minimum representable: 0.00390625. "
        "All dynamics will be frozen."
    ]
    assert quantise_graph(_graph(dt=0.002), Q).warnings == []
    assert quantise_graph(_graph(dt=0.0), Q).warnings == []
