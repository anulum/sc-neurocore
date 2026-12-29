# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The causality measures of the engine agree with Python

"""The engine's Granger causality and directed spectral measures against the Python functions.

The Python functions are in ``sc_neurocore.analysis``, which only a source checkout has, so these
comparisons do not run on an installed wheel. ``test_causality_engine_binding_runtime.py`` compares
the installed engine with the formulas written out.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis import spike_stats
from tests.causality_trains_support import chained_trains
from tests.engine_requirement import require_engine

engine = require_engine()


@pytest.mark.parametrize("order", [1, 3, 5])
@pytest.mark.parametrize("bin_size", [1, 7, 10])
def test_causality_has_the_values_of_python(order: int, bin_size: int) -> None:
    """All five measures agree with the Python functions on random trains with a chain in them."""
    trains = chained_trains(100 * order + bin_size)
    first, second, third = trains
    pairwise = spike_stats.pairwise_granger_causality(first, third, bin_size, order)
    assert engine.py_pairwise_granger_causality(first, third, bin_size, order) == pytest.approx(
        pairwise, rel=1e-6, abs=1e-10
    )
    conditional = spike_stats.conditional_granger_causality(first, third, second, bin_size, order)
    got = engine.py_conditional_granger_causality(first, third, second, bin_size, order)
    assert got == pytest.approx(conditional, rel=1e-6, abs=1e-10)
    for name in (
        "spectral_granger_causality",
        "partial_directed_coherence",
        "directed_transfer_function",
    ):
        python = getattr(spike_stats, name)(trains, bin_size, order, 9)
        values, neurons, n_freqs = getattr(engine, f"py_{name}")(trains, bin_size, order, 9)
        assert (neurons, n_freqs) == (3, 9)
        np.testing.assert_allclose(values.reshape(3, 3, 9), python, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("order", [4, 5])
def test_sixteen_bins_have_the_value_of_python(order: int) -> None:
    """The shortest trains that carry a model of order 4, and are too short for order 5, agree too."""
    source, target, _ = chained_trains(23, 160)
    assert engine.py_pairwise_granger_causality(source, target, 10, order) == pytest.approx(
        spike_stats.pairwise_granger_causality(source, target, 10, order), rel=1e-6
    )


def test_input_that_python_refuses_is_refused_with_its_message() -> None:
    """Numbers below one, no train and trains with different numbers of bins raise the same error."""
    trains = chained_trains(29, 200)
    uneven = [trains[0], trains[1][:150]]
    calls: list[tuple[str, tuple[Any, ...]]] = [
        ("pairwise_granger_causality", (*trains[:2], 0, 2)),
        ("pairwise_granger_causality", (*trains[:2], 5, 0)),
        ("conditional_granger_causality", (*trains, 0, 2)),
        ("conditional_granger_causality", (*trains, 5, 0)),
    ]
    for name in (
        "spectral_granger_causality",
        "partial_directed_coherence",
        "directed_transfer_function",
    ):
        calls += [(name, (trains, *numbers)) for numbers in ((0, 2, 9), (5, 0, 9), (5, 2, 0))]
        calls += [(name, ([],)), (name, (uneven,)), (name, (uneven[::-1],))]
    for name, arguments in calls:
        with pytest.raises(ValueError) as python:
            getattr(spike_stats, name)(*arguments)
        with pytest.raises(ValueError) as got:
            getattr(engine, f"py_{name}")(*arguments)
        assert str(got.value) == str(python.value)
