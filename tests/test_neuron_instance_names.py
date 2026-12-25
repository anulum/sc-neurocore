# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the names that a neuron wrapper takes

"""Refuse names and widths that no neuron module has."""

from __future__ import annotations

import pytest

from sc_neurocore.compiler.intelligence import generate_tmr_wrapper


@pytest.mark.parametrize("width", [0, -8, 16.0, True])
def test_a_width_is_a_positive_integer(width: int) -> None:
    """The word of the neuron and every parameter have at least one bit."""
    with pytest.raises(ValueError, match="width of 'data_width' must be a positive integer"):
        generate_tmr_wrapper("leaky", data_width=width)
    with pytest.raises(ValueError, match="width of 'P_E_L' must be a positive integer"):
        generate_tmr_wrapper("leaky", params={"P_E_L": width})


@pytest.mark.parametrize(
    ("states", "params", "shared"),
    [
        (["v", "v"], {}, "v_out"),
        (["spike"], {}, "spike_out"),
        (["v"], {"en": 1}, "en"),
        (["v"], {"v_out": 16}, "v_out"),
        (["v"], {"v_voted": 16}, "v_voted"),
        (["v", "u"], {"u_b": 16}, "u_b"),
        (["v"], {"spike_c": 1}, "spike_c"),
        (["v"], {"inst_a": 1}, "inst_a"),
        (["v"], {"seu_detected": 1}, "seu_detected"),
    ],
)
def test_no_name_is_declared_twice(states: list[str], params: dict[str, int], shared: str) -> None:
    """The message names the port, wire or instance that would exist twice."""
    with pytest.raises(ValueError, match=rf"declare a name twice: .*'{shared}'"):
        generate_tmr_wrapper("leaky", state_vars=states, params=params)


def test_a_neuron_has_a_name_and_a_state() -> None:
    """An empty list is not the default, and an empty name is no module."""
    with pytest.raises(ValueError, match="at least one state"):
        generate_tmr_wrapper("leaky", state_vars=[])
    with pytest.raises(ValueError, match="module name"):
        generate_tmr_wrapper("")
