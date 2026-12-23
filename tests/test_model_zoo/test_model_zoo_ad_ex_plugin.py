# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the adaptive exponential neuron among the plugins

"""Metadata, units, state and reset of the AdEx plugin."""

from __future__ import annotations

import pint
import pytest

from sc_neurocore.model_zoo.model_zoo import (
    AdExPlugin,
    NeuronState,
)


class TestAdExPlugin:
    """Metadata, state and reset of the AdEx plugin."""

    def test_meta_name(self) -> None:
        """The AdEx plugin is named AdEx."""
        plugin = AdExPlugin()
        assert plugin.meta().name == "AdEx"

    def test_the_stated_units_give_the_published_time_constants(self) -> None:
        """281 pF and 30 nS make 9.37 ms, and 4 nS is the coupling of Brette and Gerstner."""
        plugin = AdExPlugin()
        units = plugin.meta().parameters
        ureg = pint.UnitRegistry()
        value = {
            name: ureg.Quantity(number, units[name].rsplit("(", 1)[1].rstrip(")"))
            for name, number in plugin.default_params().items()
        }
        assert (value["C"] / value["gL"]).to("ms").magnitude == pytest.approx(9.3667, abs=1e-3)
        assert value["a"].to("nS").magnitude == pytest.approx(4.0)

    def test_state_has_adaptation(self) -> None:
        """The AdEx state holds the adaptation variable."""
        state = AdExPlugin().default_state()
        assert "w" in state.as_dict()

    def test_reset_increments_w(self) -> None:
        """A reset adds the jump b to the adaptation variable."""
        plugin = AdExPlugin()
        params = plugin.default_params()
        state = NeuronState({"V": 25.0, "w": 1.0})
        reset = plugin.reset(state, params)
        assert reset["w"] == 1.0 + params["b"]
