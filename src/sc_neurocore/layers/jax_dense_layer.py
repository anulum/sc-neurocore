# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — JAX-accelerated Stochastic Dense Layer

"""JAX-accelerated Stochastic Dense Layer.

This module implements a dense layer of LIF neurons using JAX for
vectorized, JIT-compiled execution on the processors, GPUs and TPUs that the
installed JAX finds.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Any, Literal, Optional

import numpy as np

from sc_neurocore.accel.jax_backend import Array, jnp, jax, jax_lif_step, require_jax
from sc_neurocore.constants import (
    LAYER_DEFAULT_LENGTH,
    LIF_DT,
    LIF_V_REST,
    LIF_V_RESET,
    LIF_V_THRESHOLD,
    LIF_TAU_MEM,
    LIF_RESISTANCE,
    LIF_LAYER_NOISE_STD,
)

_ALLOWED_NEURON_PARAMS = frozenset(
    {
        "v_rest",
        "v_reset",
        "v_threshold",
        "tau_mem",
        "resistance",
        "noise_std",
    }
)
_MAX_JAX_SEED = 2**32 - 1


@dataclass
class JaxSCDenseLayer:
    """JAX-accelerated stochastic dense layer of LIF neurons.

    Without JAX, or with a JAX that cannot be loaded, the construction is refused with a
    :class:`~sc_neurocore.exceptions.SCDependencyError`.

    Attributes
    ----------
    n_neurons : int
        Number of neurons.
    n_inputs : int
        Number of inputs of each neuron.
    bitstream_length : int, default=LAYER_DEFAULT_LENGTH
        Length of a stream of the layer that this one stands for; the steps do not use it.
    dt_ms : float, default=LIF_DT
        Time of a step in milliseconds.
    neuron_params : Optional[dict[str, Any]], default=None
        ``v_rest``, ``v_reset``, ``v_threshold``, ``tau_mem``, ``resistance`` and
        ``noise_std``; the ones left out have the values of the package.
    seed : Optional[int], default=None
        Seed of the weights and of the noise. Without it each layer draws its own.
    weights : Any, default=None
        Matrix of shape (neurons, inputs); small random weights without it.

    Examples
    --------
    >>> layer = JaxSCDenseLayer(n_neurons=10, n_inputs=5, seed=0)  # doctest: +SKIP
    >>> import jax.numpy as jnp  # doctest: +SKIP
    >>> spikes = layer.step(jnp.ones(10) * 0.5)  # doctest: +SKIP
    >>> spikes.shape  # doctest: +SKIP
    (10,)
    """

    n_neurons: int
    n_inputs: int
    bitstream_length: int = LAYER_DEFAULT_LENGTH
    dt_ms: float = LIF_DT
    neuron_params: Optional[dict[str, Any]] = None
    seed: Optional[int] = None
    weights: Any = None

    def __post_init__(self) -> None:
        """Check the arguments and give the neurons, the weights and the noise their start."""
        require_jax("JaxSCDenseLayer")

        if self.neuron_params is None:
            self.neuron_params = {}

        self._validate_config()

        self.v_rest = self._finite_param("v_rest", self.neuron_params.get("v_rest", LIF_V_REST))
        self.v_reset = self._finite_param("v_reset", self.neuron_params.get("v_reset", LIF_V_RESET))
        self.v_threshold = self._finite_param(
            "v_threshold", self.neuron_params.get("v_threshold", LIF_V_THRESHOLD)
        )
        self.tau_mem = self._positive_param(
            "tau_mem", self.neuron_params.get("tau_mem", LIF_TAU_MEM)
        )
        self.resistance = self._positive_param(
            "resistance", self.neuron_params.get("resistance", LIF_RESISTANCE)
        )
        self.noise_std = self._nonnegative_param(
            "noise_std", self.neuron_params.get("noise_std", LIF_LAYER_NOISE_STD)
        )
        self.alpha = float(self.dt_ms / self.tau_mem)

        self.v = jnp.full((self.n_neurons,), self.v_rest)
        if self.seed is None:
            start = int(np.random.SeedSequence().generate_state(1)[0])
        else:
            start = self.seed
        # JAX asks for one use of each key: one draws the weights, the other goes to the noise.
        weights_key, self.rng_key = jax.random.split(jax.random.PRNGKey(start))
        self.weights = self._initialise_weights(weights_key)

    @staticmethod
    def _positive_int(name: str, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")

    @staticmethod
    def _finite_param(name: str, value: Any) -> float:
        if not isinstance(value, int | float) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite")
        return float(value)

    @classmethod
    def _positive_param(cls, name: str, value: Any) -> float:
        result = cls._finite_param(name, value)
        if result <= 0.0:
            raise ValueError(f"{name} must be positive")
        return result

    @classmethod
    def _nonnegative_param(cls, name: str, value: Any) -> float:
        result = cls._finite_param(name, value)
        if result < 0.0:
            raise ValueError(f"{name} must be non-negative")
        return result

    def _validate_config(self) -> None:
        self._positive_int("n_neurons", self.n_neurons)
        self._positive_int("n_inputs", self.n_inputs)
        self._positive_int("bitstream_length", self.bitstream_length)
        self.dt_ms = self._positive_param("dt_ms", self.dt_ms)
        unknown = set(self.neuron_params or {}) - _ALLOWED_NEURON_PARAMS
        if unknown:
            joined = ", ".join(sorted(unknown))
            raise ValueError(f"neuron_params contains unknown keys: {joined}")
        if self.seed is not None:
            if isinstance(self.seed, bool) or not isinstance(self.seed, int):
                raise ValueError("seed must be a non-negative integer")
            if self.seed < 0 or self.seed > _MAX_JAX_SEED:
                raise ValueError(f"seed must be in [0, {_MAX_JAX_SEED}]")

    def _initialise_weights(self, key: Array) -> Any:
        if self.weights is None:
            return jax.random.normal(key, (self.n_neurons, self.n_inputs)) * 0.1

        arr = jnp.asarray(self.weights)
        if not np.issubdtype(np.dtype(arr.dtype), np.floating):
            raise ValueError("weights must be a floating-point array")
        if arr.shape != (self.n_neurons, self.n_inputs):
            raise ValueError(
                f"weights shape {arr.shape} must match layer shape {(self.n_neurons, self.n_inputs)}"
            )
        if not np.isfinite(np.asarray(arr)).all():
            raise ValueError("weights must contain only finite values")
        return arr

    def _go_through_the_weights(self, name: str, length: int, values: str | None) -> bool:
        """Say whether values of this length are inputs and not currents."""
        lengths = {"inputs": self.n_inputs, "currents": self.n_neurons}
        if values is None:
            fitting = [kind for kind, expected in lengths.items() if expected == length]
            if len(fitting) == 2:
                raise ValueError(
                    f"the layer has {length} inputs and {length} neurons: say with "
                    f"values='inputs' or values='currents' what {name} holds"
                )
            values = fitting[0] if fitting else None
        elif values not in lengths:
            raise ValueError("values must be 'inputs', 'currents' or None")
        if values is None or lengths[values] != length:
            raise ValueError(
                f"{name} shape does not fit: {length} values for {self.n_inputs} inputs "
                f"or {self.n_neurons} currents"
            )
        return values == "inputs"

    def _checked(self, name: str, given: Any, ndim: int, values: str | None) -> tuple[Any, bool]:
        """Return the array and whether its rows go through the weights."""
        arr = jnp.asarray(given)
        if not np.issubdtype(np.dtype(arr.dtype), np.floating):
            raise ValueError(f"{name} must be a floating-point array")
        if arr.ndim != ndim:
            raise ValueError(f"{name} must be {ndim}-D, got shape {arr.shape}")
        if arr.shape[0] == 0:
            raise ValueError(f"{name} must be non-empty")
        project = self._go_through_the_weights(name, arr.shape[-1], values)
        if not np.isfinite(np.asarray(arr)).all():
            raise ValueError(f"{name} must contain only finite values")
        return arr, project

    def step(self, I_t: Array, values: Literal["inputs", "currents"] | None = None) -> Array:
        """Advance the entire layer by one time step.

        One Euler step of ``dt_ms`` for the neuron of
        :class:`~sc_neurocore.neurons.stochastic_lif.StochasticLIFNeuron`: the leak and the
        input grow with ``dt_ms``, the noise with its square root.

        Parameters
        ----------
        I_t : Array
            One value for each input, which goes through the weights, or one current for
            each neuron.
        values : Literal["inputs", "currents"] | None, default=None
            Which of the two the values are. Without it their number decides; a layer
            with as many inputs as neurons needs it.

        Returns
        -------
        Array
            The spike of each neuron as uint8. A :class:`ValueError` says what is wrong
            with the values.
        """
        given, project = self._checked("I_t", I_t, 1, values)
        current = self.weights @ given if project else given
        self.rng_key, subkey = jax.random.split(self.rng_key)
        # Both as in StochasticLIFNeuron: the input grows with the time of the step, the
        # noise with its square root.
        noise = jax.random.normal(subkey, (self.n_neurons,)) * (
            self.noise_std * math.sqrt(self.dt_ms)
        )

        self.v, spikes = jax_lif_step(
            self.v,
            current * self.dt_ms,
            self.v_rest,
            self.v_reset,
            self.v_threshold,
            self.alpha,
            self.resistance,
            noise,
        )
        res: Array = spikes
        return res

    def run(self, currents: Array, values: Literal["inputs", "currents"] | None = None) -> Array:
        """Run for multiple steps.

        Parameters
        ----------
        currents : Array
            One row for each step, as :meth:`step` takes it.
        values : Literal["inputs", "currents"] | None, default=None
            What the rows hold, as in :meth:`step`.

        Returns
        -------
        Array
            One row of spikes for each step. A :class:`ValueError` says what is wrong
            with the values.
        """
        # Note: In a production JAX implementation, we would use jax.lax.scan
        # for maximum performance.

        rows, _ = self._checked("currents", currents, 2, values)
        return jnp.stack([self.step(row, values) for row in rows])

    def reset(self) -> None:
        """Return every neuron to rest; the weights and the noise go on."""
        self.v = jnp.full((self.n_neurons,), self.v_rest)
