# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Base interface for sc-neurocore adapters

"""Interface of the adapters that run a model of another field and give its state as bitstreams."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ..accel.jax_backend import jnp


class BaseStochasticAdapter(ABC):
    """A model of another field that stochastic layers can read.

    The sixteen adapters of :mod:`sc_neurocore.adapters.holonomic` keep the state of their model
    themselves. The classes for file formats that stand in the same registry are no adapters of
    this kind.
    """

    @abstractmethod
    def encode(self, state: Any) -> jnp.ndarray:
        """Turn a state into bitstreams.

        Parameters
        ----------
        state : Any
            State to encode. An adapter that keeps its own state, as the sixteen layers do, encodes
            that one and does not read the argument.

        Returns
        -------
        jnp.ndarray
            Zeros and ones, with the bits of one quantity along the last axis.
        """
        ...

    @abstractmethod
    def step_jax(self, dt: float, inputs: jnp.ndarray | None = None) -> jnp.ndarray:
        """Advance the model by one step.

        Parameters
        ----------
        dt : float
            Length of the step in the time of the model.
        inputs : jnp.ndarray | None, default=None
            Bitstreams that drive the model, or None for a step without input.

        Returns
        -------
        jnp.ndarray
            Bitstreams of the new state.
        """
        ...

    @abstractmethod
    def decode(self, bitstreams: jnp.ndarray) -> Any:
        """Turn bitstreams into observables of the model.

        Parameters
        ----------
        bitstreams : jnp.ndarray
            Bitstreams as :meth:`encode` gives them.

        Returns
        -------
        Any
            Observables, in a form of the adapter's own.
        """
        ...

    @abstractmethod
    def get_metrics(self) -> dict[str, float]:
        """Return a few numbers of the present state to follow.

        Returns
        -------
        dict[str, float]
            Values by name, such as a coherence or a concentration of the model.
        """
        ...
