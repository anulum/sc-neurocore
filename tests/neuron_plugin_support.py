# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — A neuron plugin of a user for the tests of the model zoo

"""Give the model zoo a plugin that only does what the base class asks for."""

from __future__ import annotations

from sc_neurocore.model_zoo.model_zoo import NeuronPlugin, NeuronState, PluginMeta


class DecayPlugin(NeuronPlugin):
    """A plugin of a user who states no equations: a potential that only decays."""

    def meta(self) -> PluginMeta:
        """Return the name that the refusal has to give."""
        return PluginMeta("Decay", "0.1", "A user", "Decays.", state_variables=["V"])

    def default_state(self) -> NeuronState:
        """Start with a potential of one."""
        return NeuronState({"V": 1.0})

    def default_params(self) -> dict[str, float]:
        """Return the rate in 1/s."""
        return {"rate": 10.0}

    def ode_dynamics(
        self, state: NeuronState, current: float, params: dict[str, float], dt: float
    ) -> NeuronState:
        """Take one Euler step."""
        return NeuronState({"V": state["V"] * (1.0 - params["rate"] * dt) + current})

    def threshold_check(self, state: NeuronState, params: dict[str, float]) -> bool:
        """Fire while the potential is above two."""
        return state["V"] > 2.0

    def reset(self, state: NeuronState, params: dict[str, float]) -> NeuronState:
        """Go back to the potential of the start."""
        return self.default_state()
