# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — input checks of the wrappers of the energy, working-memory and field models

"""The Go, Mojo and Julia wrappers check a batch before they ask for a kernel."""

from __future__ import annotations

import re

import numpy as np
import pytest

from sc_neurocore.accel.finite_vector import C_INT_MAX
from tests.fidelity_model_batches import BATCHES, require_lane, wrapper_batch

_WRAPPERS = ("go", "mojo", "julia")
#: Input traces that are one row of numbers: model, argument of the dispatcher and of the wrappers.
_ROWS = [
    ("energy_lif", "currents", "currents"),
    ("sc_normalized_energy_lif", "currents", "currents"),
    ("brunel_wang", "i_ampa_ext", "ext"),
    ("brunel_wang", "s_ampa_rec", "ampa"),
    ("brunel_wang", "s_nmda_rec", "nmda"),
    ("brunel_wang", "s_gaba", "gaba"),
    ("compte_wm", "currents", "currents"),
    ("compte_wm", "recurrent_events", "recurrent_events"),
    ("compte_wm", "external_events", "external_events"),
    ("compte_wm", "inhibitory_events", "inhibitory_events"),
    ("amari_field", "u_init", "u_init"),
]
_GATES = [row for row in _ROWS if row[0] == "brunel_wang"]
_EVENTS = [row for row in _ROWS if row[1].endswith("_events")]


@pytest.mark.parametrize("lane", _WRAPPERS)
@pytest.mark.parametrize(("model", "argument", "name"), _ROWS)
def test_a_trace_that_is_no_finite_row_is_refused(
    lane: str, model: str, argument: str, name: str
) -> None:
    """The refusal names the argument."""
    arguments = BATCHES[model].arguments
    with pytest.raises(ValueError, match=rf"^{name} must be one-dimensional: got shape \(2, 2\)$"):
        wrapper_batch(lane, model, arguments | {argument: np.zeros((2, 2))})
    for value in (np.nan, np.inf):
        with pytest.raises(ValueError, match=f"^{name} must contain only finite values$"):
            wrapper_batch(lane, model, arguments | {argument: [0.0, 0.0, 0.0, value]})


@pytest.mark.parametrize(("model", "argument", "name"), _ROWS)
def test_more_values_than_a_go_kernel_counts_are_refused(
    model: str, argument: str, name: str
) -> None:
    """A count beyond the C type would reach the kernel as another number."""
    too_long = np.broadcast_to(np.asarray([1.0]), (C_INT_MAX + 1,))
    with pytest.raises(ValueError, match=f"^{name} length must be at most {C_INT_MAX}: got "):
        wrapper_batch("go", model, BATCHES[model].arguments | {argument: too_long})


@pytest.mark.parametrize("lane", _WRAPPERS)
@pytest.mark.parametrize(("model", "argument", "name"), [*_GATES[1:], *_EVENTS])
def test_a_trace_of_another_length_is_refused(
    lane: str, model: str, argument: str, name: str
) -> None:
    """The kernel gets one count, so that it would read beyond the end of a shorter trace."""
    arguments = BATCHES[model].arguments
    first = "ext" if model == "brunel_wang" else "currents"
    text = f"^{name} and {first} must be equal-length: got 5 and 6 values$"
    with pytest.raises(ValueError, match=text):
        wrapper_batch(lane, model, arguments | {argument: arguments[argument][:5]})


@pytest.mark.parametrize("lane", _WRAPPERS)
@pytest.mark.parametrize(("model", "argument", "name"), _GATES)
def test_a_negative_gate_is_refused(lane: str, model: str, argument: str, name: str) -> None:
    """A gate is a sum of open fractions."""
    gate = [0.1, 0.2, 0.0, 0.0, 0.1, -0.1]
    with pytest.raises(ValueError, match=f"^{name} must contain only non-negative values$"):
        wrapper_batch(lane, model, BATCHES[model].arguments | {argument: gate})


@pytest.mark.parametrize("lane", _WRAPPERS)
@pytest.mark.parametrize(("model", "argument", "name"), _EVENTS)
@pytest.mark.parametrize("value", [0.7, 2, -1])
def test_an_event_is_zero_or_one(
    lane: str, model: str, argument: str, name: str, value: float
) -> None:
    """A fraction is refused and not cut off to an integer."""
    events = [0, 1, 0, 0, 1, value]
    with pytest.raises(ValueError, match=f"^{name} must contain only zero or one$"):
        wrapper_batch(lane, model, BATCHES[model].arguments | {argument: events})


@pytest.mark.parametrize("lane", _WRAPPERS)
def test_a_field_input_has_one_finite_column_for_each_site(lane: str) -> None:
    """The kernel gets the number of sites once, from the state."""
    arguments = BATCHES["amari_field"].arguments
    for shape in ((2, 4), (5, 2), (5,), (1, 2, 5)):
        text = f"^currents must have the shape \\(steps, 5\\): got shape {re.escape(str(shape))}$"
        with pytest.raises(ValueError, match=text):
            wrapper_batch(lane, "amari_field", arguments | {"currents": np.zeros(shape)})
    with pytest.raises(ValueError, match="^currents must contain only finite values$"):
        wrapper_batch(lane, "amari_field", arguments | {"currents": [[0.0] * 4 + [np.inf]]})


def test_a_go_kernel_counts_the_rows_of_a_field_input_in_a_c_int() -> None:
    """More steps than the C type holds are refused before the table is copied."""
    too_long = np.broadcast_to(np.zeros(5), (C_INT_MAX + 1, 5))
    with pytest.raises(ValueError, match=f"^currents length must be at most {C_INT_MAX}: got "):
        wrapper_batch(
            "go", "amari_field", BATCHES["amari_field"].arguments | {"currents": too_long}
        )


@pytest.mark.parametrize("lane", ["go", "mojo"])
def test_a_field_input_of_another_layout_reaches_the_kernel_row_by_row(lane: str) -> None:
    """Columns first, every second site of a wider table and 32-bit numbers give the same field."""
    require_lane("amari_field", lane)
    arguments = BATCHES["amari_field"].arguments
    table = np.asarray(arguments["currents"], dtype=np.float32)
    wide = np.zeros((2, 10))
    wide[:, ::2] = table
    expected = wrapper_batch(
        lane, "amari_field", arguments | {"currents": table.astype(np.float64)}
    )
    for currents in (np.asfortranarray(table.astype(np.float64)), wide[:, ::2], table):
        computed = wrapper_batch(lane, "amari_field", arguments | {"currents": currents})
        for name, values in expected.items():
            np.testing.assert_array_equal(computed[name], values)


@pytest.mark.parametrize("lane", ["go", "mojo"])
@pytest.mark.parametrize("model", list(BATCHES))
def test_an_argument_too_many_is_refused(lane: str, model: str) -> None:
    """A parameter too many would move the input trace out of its place."""
    with pytest.raises(TypeError, match="positional arguments"):
        wrapper_batch(lane, model, {"one_more": 0.5, **BATCHES[model].arguments})
