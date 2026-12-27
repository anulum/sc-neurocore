# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — JAX backend for SC-NeuroCore

"""JAX backend for SC-NeuroCore.

Provides JAX-accelerated primitives for stochastic computing, unlocking
automatic differentiation, JIT compilation (XLA), and native TPU/GPU scaling.

Usage::

    from sc_neurocore.accel.jax_backend import jnp, HAS_JAX, to_jax, to_host
    from sc_neurocore.accel.jax_backend import jax_pack_bitstream, jax_vec_mac

    if HAS_JAX:
        bits = jnp.array([1, 0, 1, 1], dtype=jnp.uint8)
        packed = jax_pack_bitstream(bits)
"""

from __future__ import annotations

import math
import types
from typing import Any

import numpy as np

from sc_neurocore.exceptions import SCDependencyError, SCEncodingError

_WHY_NO_JAX: Exception | None

try:
    import jax as _jax
    import jax.numpy as jnp

    jax: Any = _jax
    jax.config.update("jax_enable_x64", True)
    HAS_JAX = True
    _WHY_NO_JAX = None
except Exception as error:
    # Not only ImportError: jaxlib raises RuntimeError on a processor that lacks the
    # instructions it was built for.
    HAS_JAX = False
    jnp: types.ModuleType = np  # type: ignore[no-redef]
    jax = None
    _WHY_NO_JAX = error

_NO_JAX = (
    "JAX is not installed. Install with: pip install sc-neurocore[jax]"
    if isinstance(_WHY_NO_JAX, ModuleNotFoundError)
    else "JAX is installed but cannot be loaded on this host; the cause of this error says why"
)

__all__ = [
    "jax",
    "jnp",
    "HAS_JAX",
    "JAX_SURROGATE_PATHS",
    "require_jax",
    "to_jax",
    "to_host",
    "jax_pack_bitstream",
    "jax_vec_and",
    "jax_popcount",
    "jax_vec_mac",
    "jax_lif_step",
    "jax_forward_pass",
    "jax_surrogate_loss",
    "jax_surrogate_gradient_step",
]

JAX_SURROGATE_PATHS = ("custom_vjp", "legacy_stop_gradient")


def require_jax(what: str) -> None:
    """Refuse to go on where JAX is missing or cannot be loaded.

    Parameters
    ----------
    what : str
        What needs JAX; the refusal begins with it.

    Raises
    ------
    SCDependencyError
        If JAX is not installed or its import failed. The cause is what the import raised.
    """
    if not HAS_JAX:
        raise SCDependencyError(f"{what} needs JAX. {_NO_JAX}") from _WHY_NO_JAX


def to_jax(arr: Any) -> Any:
    """Move a NumPy array to the JAX device."""
    if HAS_JAX:
        return jnp.asarray(arr)
    return arr


def to_host(arr: Any) -> np.ndarray[Any, Any]:
    """Bring a JAX array back to host RAM as a NumPy array."""
    return np.asarray(arr)


# ---------------------------------------------------------------------------
# JAX-accelerated bitstream primitives
# ---------------------------------------------------------------------------

if HAS_JAX:

    def _validate_positive_int(name: str, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")

    def _validate_positive_finite_scalar(name: str, value: float) -> None:
        if not isinstance(value, int | float) or not math.isfinite(float(value)) or value <= 0.0:
            raise ValueError(f"{name} must be a positive finite scalar")

    def _validate_finite_scalar(name: str, value: float) -> None:
        if not isinstance(value, int | float) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite")

    def _validate_floating_array(name: str, value: Any) -> jax.Array:
        arr = jnp.asarray(value)
        if not np.issubdtype(np.dtype(arr.dtype), np.floating):
            raise ValueError(f"{name} must be a floating-point array")
        return arr

    def _validate_lif_array(
        name: str, value: Any, expected_shape: tuple[int, ...] | None = None
    ) -> jax.Array:
        arr = _validate_floating_array(name, value)
        if arr.size == 0 or 0 in arr.shape:
            raise ValueError(f"{name} must be a non-empty floating-point array")
        if expected_shape is not None and arr.shape != expected_shape:
            raise ValueError(f"{name} shape {arr.shape} must match v shape {expected_shape}")
        _validate_concrete_finite_array(name, arr)
        return arr

    def _validate_uint64_array(name: str, value: Any) -> jax.Array:
        arr = jnp.asarray(value)
        if arr.dtype != jnp.uint64:
            raise ValueError(f"{name} must be a non-empty uint64 array")
        if arr.size == 0 or 0 in arr.shape:
            raise ValueError(f"{name} must be a non-empty uint64 array")
        return arr

    def _validate_concrete_finite_array(name: str, value: Any) -> None:
        if isinstance(value, jax.core.Tracer):
            return
        arr = np.asarray(value)
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} must contain only finite values")

    def _validate_surrogate_inputs(
        weights: list[jax.Array],
        x: jax.Array,
        targets: jax.Array,
        n_steps: int,
        beta: float,
        threshold: float,
        surrogate_path: str,
    ) -> tuple[list[jax.Array], jax.Array, jax.Array]:
        _validate_positive_int("n_steps", n_steps)
        _validate_positive_finite_scalar("beta", beta)
        _validate_finite_scalar("threshold", threshold)

        if surrogate_path not in JAX_SURROGATE_PATHS:
            valid = ", ".join(JAX_SURROGATE_PATHS)
            raise ValueError(f"Unknown surrogate_path {surrogate_path!r}; expected one of: {valid}")

        if len(weights) == 0:
            raise ValueError("weights must contain at least one layer")

        x_arr = _validate_floating_array("x", x)
        targets_arr = _validate_floating_array("targets", targets)
        if x_arr.ndim != 2:
            raise ValueError(f"x must be 2-D, got {x_arr.ndim}-D")
        if targets_arr.ndim != 2:
            raise ValueError(f"targets must be 2-D, got {targets_arr.ndim}-D")
        if x_arr.shape[0] != targets_arr.shape[0]:
            raise ValueError(
                f"targets batch dimension {targets_arr.shape[0]} does not match x batch "
                f"dimension {x_arr.shape[0]}"
            )
        _validate_concrete_finite_array("x", x_arr)
        _validate_concrete_finite_array("targets", targets_arr)

        validated_weights = []
        expected_input_dim = x_arr.shape[1]
        for idx, weight in enumerate(weights):
            weight_arr = _validate_floating_array(f"weights[{idx}]", weight)
            if weight_arr.ndim != 2:
                raise ValueError(f"weights[{idx}] must be 2-D, got {weight_arr.ndim}-D")
            if 0 in weight_arr.shape:
                raise ValueError(f"weights[{idx}] must not have empty dimensions")
            if weight_arr.shape[1] != expected_input_dim:
                raise ValueError(
                    f"weights[{idx}] input dimension {weight_arr.shape[1]} does not match "
                    f"previous layer dimension {expected_input_dim}"
                )
            _validate_concrete_finite_array(f"weights[{idx}]", weight_arr)
            validated_weights.append(weight_arr)
            expected_input_dim = weight_arr.shape[0]

        if targets_arr.shape[1] != expected_input_dim:
            raise ValueError(
                f"targets output dimension {targets_arr.shape[1]} does not match final "
                f"layer dimension {expected_input_dim}"
            )

        return validated_weights, x_arr, targets_arr

    def _validate_forward_inputs(
        weights: list[jax.Array],
        x: Any,
        n_steps: int,
        v_rest: float,
        v_reset: float,
        v_threshold: float,
        alpha: float,
    ) -> tuple[list[jax.Array], jax.Array]:
        _validate_positive_int("n_steps", n_steps)
        _validate_finite_scalar("v_rest", v_rest)
        _validate_finite_scalar("v_reset", v_reset)
        _validate_finite_scalar("v_threshold", v_threshold)
        _validate_positive_finite_scalar("alpha", alpha)
        if len(weights) == 0:
            raise ValueError("weights must contain at least one layer")

        x_arr = _validate_floating_array("x", x)
        if x_arr.ndim != 2:
            raise ValueError(f"x must be 2-D, got {x_arr.ndim}-D")
        if 0 in x_arr.shape:
            raise ValueError("x must not have empty dimensions")
        _validate_concrete_finite_array("x", x_arr)

        validated_weights = []
        expected_input_dim = x_arr.shape[1]
        for idx, weight in enumerate(weights):
            weight_arr = _validate_floating_array(f"weights[{idx}]", weight)
            if weight_arr.ndim != 2:
                raise ValueError(f"weights[{idx}] must be 2-D, got {weight_arr.ndim}-D")
            if 0 in weight_arr.shape:
                raise ValueError(f"weights[{idx}] must not have empty dimensions")
            if weight_arr.shape[1] != expected_input_dim:
                raise ValueError(
                    f"weights[{idx}] input dimension {weight_arr.shape[1]} does not match "
                    f"previous layer dimension {expected_input_dim}"
                )
            _validate_concrete_finite_array(f"weights[{idx}]", weight_arr)
            validated_weights.append(weight_arr)
            expected_input_dim = weight_arr.shape[0]

        return validated_weights, x_arr

    def _fast_sigmoid_grad(v: jax.Array, beta: jax.Array, threshold: jax.Array) -> jax.Array:
        centered = v - threshold
        return 1.0 / (1.0 + jnp.abs(beta * centered)) ** 2

    @jax.custom_vjp
    def _custom_vjp_superspike(v: jax.Array, beta: jax.Array, threshold: jax.Array) -> jax.Array:
        return (v >= threshold).astype(v.dtype)

    def _custom_vjp_superspike_fwd(
        v: jax.Array, beta: jax.Array, threshold: jax.Array
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
        return _custom_vjp_superspike(v, beta, threshold), (v, beta, threshold)

    def _custom_vjp_superspike_bwd(
        res: tuple[jax.Array, jax.Array, jax.Array], g: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        v, beta, threshold = res
        grad = _fast_sigmoid_grad(v, beta, threshold)
        return g * grad, jnp.zeros_like(beta), jnp.zeros_like(threshold)

    _custom_vjp_superspike.defvjp(
        _custom_vjp_superspike_fwd,
        _custom_vjp_superspike_bwd,
    )

    def _legacy_stop_gradient_spike(
        v: jax.Array, beta: jax.Array, threshold: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        centered = v - threshold
        surrogate_rate = 1.0 / (1.0 + jnp.abs(beta * centered))
        spike_hard = (v >= threshold).astype(v.dtype)
        spike_reset = surrogate_rate + jax.lax.stop_gradient(spike_hard - surrogate_rate)
        return surrogate_rate, spike_reset

    def _jax_loss_with_custom_vjp_surrogate(
        weights: list[jax.Array],
        x: jax.Array,
        targets: jax.Array,
        n_steps: int,
        beta: float,
        threshold: float,
    ) -> jax.Array:
        batch = x.shape[0]
        spikes_in = x
        beta_arr = jnp.asarray(beta, dtype=x.dtype)
        threshold_arr = jnp.asarray(threshold, dtype=x.dtype)

        for W in weights:
            n_out = W.shape[0]
            v = jnp.zeros((batch, n_out), dtype=x.dtype)
            spike_sum = jnp.zeros((batch, n_out), dtype=x.dtype)
            for _t in range(n_steps):
                current = spikes_in @ W.T
                v = 0.9 * v + current
                spikes = _custom_vjp_superspike(v, beta_arr, threshold_arr)
                spike_sum = spike_sum + spikes
                v = v * (1.0 - spikes)
            spikes_in = spike_sum / n_steps

        logits = spikes_in
        log_softmax = logits - jax.nn.logsumexp(logits, axis=-1, keepdims=True)
        ce = -jnp.sum(targets * log_softmax) / batch
        return ce

    def _jax_loss_with_legacy_stop_gradient_surrogate(
        weights: list[jax.Array],
        x: jax.Array,
        targets: jax.Array,
        n_steps: int,
        beta: float,
        threshold: float,
    ) -> jax.Array:
        batch = x.shape[0]
        spikes_in = x
        beta_arr = jnp.asarray(beta, dtype=x.dtype)
        threshold_arr = jnp.asarray(threshold, dtype=x.dtype)

        for W in weights:
            n_out = W.shape[0]
            v = jnp.zeros((batch, n_out), dtype=x.dtype)
            spike_sum = jnp.zeros((batch, n_out), dtype=x.dtype)
            for _t in range(n_steps):
                current = spikes_in @ W.T
                v = 0.9 * v + current
                surrogate_rate, spike_reset = _legacy_stop_gradient_spike(
                    v, beta_arr, threshold_arr
                )
                spike_sum = spike_sum + surrogate_rate
                v = v * (1.0 - spike_reset)
            spikes_in = spike_sum / n_steps

        logits = spikes_in
        log_softmax = logits - jax.nn.logsumexp(logits, axis=-1, keepdims=True)
        ce = -jnp.sum(targets * log_softmax) / batch
        return ce

    @jax.jit
    def _jax_pack_1d(bits: jax.Array) -> jax.Array:
        length = bits.size
        pad = (64 - length % 64) % 64
        if pad:
            bits = jnp.concatenate([bits, jnp.zeros(pad, dtype=jnp.uint8)])
        chunks = bits.reshape(-1, 64)
        powers = jnp.uint64(1) << jnp.arange(64, dtype=jnp.uint64)
        return jnp.sum(chunks.astype(jnp.uint64) * powers, axis=1)

    @jax.jit
    def _jax_pack_2d(bits: jax.Array) -> jax.Array:
        B, length = bits.shape
        pad = (64 - length % 64) % 64
        if pad:
            bits = jnp.concatenate([bits, jnp.zeros((B, pad), dtype=jnp.uint8)], axis=1)
        n_words = bits.shape[1] // 64
        chunks = bits.reshape(B, n_words, 64)
        powers = jnp.uint64(1) << jnp.arange(64, dtype=jnp.uint64)
        return jnp.sum(chunks.astype(jnp.uint64) * powers, axis=2)


def jax_pack_bitstream(bits: Any) -> Any:
    """Pack a uint8 array of zeros and ones into uint64 words, the first bit lowest.

    :func:`require_jax` refuses the call where there is no JAX.

    Parameters
    ----------
    bits : Any
        One stream, or a batch with one stream in each row.

    Returns
    -------
    Any
        JAX array with one word for each 64 bits; the last word is filled with zeros.

    Raises
    ------
    SCEncodingError
        If the array is empty, has another type or another number of dimensions, or
        holds something else than zeros and ones.
    """
    require_jax("jax_pack_bitstream")
    host_bits = np.asarray(bits)
    if host_bits.dtype != np.uint8:
        raise SCEncodingError("Expected a uint8 binary bitstream containing only 0 and 1")
    pack = {1: _jax_pack_1d, 2: _jax_pack_2d}.get(host_bits.ndim)
    if pack is None:
        raise SCEncodingError(f"Expected 1-D or 2-D, got {host_bits.ndim}-D")
    if host_bits.size == 0 or 0 in host_bits.shape:
        raise SCEncodingError("Expected a non-empty uint8 binary bitstream")
    if not np.isin(host_bits, np.array([0, 1], dtype=np.uint8)).all():
        raise SCEncodingError("Expected a uint8 binary bitstream containing only 0 and 1")

    return pack(jnp.asarray(host_bits, dtype=jnp.uint8))


if HAS_JAX:

    @jax.jit
    def _jax_vec_and_impl(a: jax.Array, b: jax.Array) -> jax.Array:
        """Bitwise AND on packed uint64 arrays (SC multiplication)."""
        return jnp.bitwise_and(a, b)

    def jax_vec_and(a: Any, b: Any) -> jax.Array:
        """Bitwise AND on matching non-empty uint64 packed arrays."""
        a_arr = _validate_uint64_array("a", a)
        b_arr = _validate_uint64_array("b", b)
        if a_arr.shape != b_arr.shape:
            raise ValueError(f"a shape {a_arr.shape} must match b shape {b_arr.shape}")
        result: jax.Array = _jax_vec_and_impl(a_arr, b_arr)
        return result

    @jax.jit
    def _jax_popcount_impl(packed: jax.Array) -> jax.Array:
        """Count the ones of each word by adding neighbouring groups of bits."""
        x = packed.astype(jnp.uint64)
        m1 = jnp.uint64(0x5555555555555555)
        m2 = jnp.uint64(0x3333333333333333)
        m4 = jnp.uint64(0x0F0F0F0F0F0F0F0F)
        h01 = jnp.uint64(0x0101010101010101)

        x = x - ((x >> jnp.uint64(1)) & m1)
        x = (x & m2) + ((x >> jnp.uint64(2)) & m2)
        x = (x + (x >> jnp.uint64(4))) & m4
        res: jax.Array = (x * h01) >> jnp.uint64(56)
        return res

    def jax_popcount(packed: Any) -> jax.Array:
        """Count the ones in each word of a non-empty uint64 array."""
        packed_arr = _validate_uint64_array("packed", packed)
        result: jax.Array = _jax_popcount_impl(packed_arr)
        return result

    @jax.jit
    def _jax_vec_mac_impl(packed_weights: jax.Array, packed_inputs: jax.Array) -> jax.Array:
        """Add up the ones of the products of each row of weights with all inputs."""
        products = jnp.bitwise_and(packed_weights, packed_inputs[None, :, :])
        counts = _jax_popcount_impl(products)
        res: jax.Array = jnp.sum(counts, axis=(1, 2))
        return res

    def jax_vec_mac(packed_weights: Any, packed_inputs: Any) -> jax.Array:
        """Multiply packed streams with AND and count the ones of each output.

        Parameters
        ----------
        packed_weights : Any
            uint64 words of shape (outputs, inputs, words).
        packed_inputs : Any
            uint64 words of shape (inputs, words).

        Returns
        -------
        jax.Array
            Number of ones of each output.

        Raises
        ------
        ValueError
            If an array is empty, has another type or does not fit the other one.
        """
        weight_arr = _validate_uint64_array("packed_weights", packed_weights)
        input_arr = _validate_uint64_array("packed_inputs", packed_inputs)
        if weight_arr.ndim != 3:
            raise ValueError(f"packed_weights must be 3-D, got {weight_arr.ndim}-D")
        if input_arr.ndim != 2:
            raise ValueError(f"packed_inputs must be 2-D, got {input_arr.ndim}-D")
        if weight_arr.shape[1] != input_arr.shape[0]:
            raise ValueError(
                f"packed_weights input dimension {weight_arr.shape[1]} does not match "
                f"packed_inputs input dimension {input_arr.shape[0]}"
            )
        if weight_arr.shape[2] != input_arr.shape[1]:
            raise ValueError(
                f"packed_weights word dimension {weight_arr.shape[2]} does not match "
                f"packed_inputs word dimension {input_arr.shape[1]}"
            )
        result: jax.Array = _jax_vec_mac_impl(weight_arr, input_arr)
        return result

    @jax.jit
    def _jax_lif_step_impl(
        v: jax.Array,
        I_t: jax.Array,
        v_rest: float,
        v_reset: float,
        v_threshold: float,
        alpha: float,
        resistance: float,
        noise: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Advance the voltages of :func:`jax_lif_step` without its checks."""
        v_next = v + (v_rest - v) * alpha + I_t * resistance + noise
        spikes = v_next >= v_threshold
        v_next = jnp.where(spikes, v_reset, v_next)
        return v_next, spikes.astype(jnp.uint8)

    def jax_lif_step(
        v: Any,
        I_t: Any,
        v_rest: float,
        v_reset: float,
        v_threshold: float,
        alpha: float,
        resistance: float,
        noise: Any,
    ) -> tuple[jax.Array, jax.Array]:
        """Advance a vector of leaky integrate-and-fire neurons by one step.

        ``dv = (v_rest - v) * alpha + I_t * resistance + noise``. The step has no time
        of its own: the caller scales the current and the noise with it.

        Parameters
        ----------
        v : Any
            Voltage of each neuron.
        I_t : Any
            Input current of each neuron.
        v_rest : float
            Voltage without input.
        v_reset : float
            Voltage after a spike.
        v_threshold : float
            A voltage that reaches it is a spike.
        alpha : float
            Part of the distance to rest that a step takes away.
        resistance : float
            Voltage for one unit of current.
        noise : Any
            Voltage added to each neuron.

        Returns
        -------
        tuple[jax.Array, jax.Array]
            The new voltages and the spikes as uint8. A :class:`ValueError` says which
            argument is not finite, has another shape or is out of its range.
        """
        _validate_finite_scalar("v_rest", v_rest)
        _validate_finite_scalar("v_reset", v_reset)
        _validate_finite_scalar("v_threshold", v_threshold)
        _validate_positive_finite_scalar("alpha", alpha)
        _validate_positive_finite_scalar("resistance", resistance)
        v_arr = _validate_lif_array("v", v)
        current_arr = _validate_lif_array("I_t", I_t, expected_shape=v_arr.shape)
        noise_arr = _validate_lif_array("noise", noise, expected_shape=v_arr.shape)
        result: tuple[jax.Array, jax.Array] = _jax_lif_step_impl(
            v_arr,
            current_arr,
            v_rest,
            v_reset,
            v_threshold,
            alpha,
            resistance,
            noise_arr,
        )
        return result

    def jax_forward_pass(
        weights: list[jax.Array],
        x: Any,
        n_steps: int,
        v_rest: float = 0.0,
        v_reset: float = 0.0,
        v_threshold: float = 1.0,
        alpha: float = 0.9,
    ) -> tuple[list[jax.Array], jax.Array]:
        """Run a stack of layers of leaky integrate-and-fire neurons.

        A step of a layer: ``v = v_rest + alpha * (v - v_rest) + W @ s_prev``, then a spike
        and ``v = v_reset`` where ``v`` reaches the threshold. The first layer gets ``x``, the
        next ones the mean rate of the spikes over all steps.

        Parameters
        ----------
        weights : list[jax.Array]
            One matrix of shape (outputs, inputs) for each layer.
        x : Any
            Input of shape (batch, inputs), the same in every step.
        n_steps : int
            Number of steps of each layer.
        v_rest : float, default=0.0
            Voltage at the start, to which a neuron returns without input.
        v_reset : float, default=0.0
            Voltage after a spike.
        v_threshold : float, default=1.0
            A voltage that reaches it is a spike.
        alpha : float, default=0.9
            Part of the distance to rest that is left after a step.

        Returns
        -------
        tuple[list[jax.Array], jax.Array]
            The spikes of each layer, of shape (steps, batch, outputs), and the last
            voltages of the last layer. A :class:`ValueError` says which argument is not
            finite or does not fit the others.
        """
        weights, x = _validate_forward_inputs(
            weights=weights,
            x=x,
            n_steps=n_steps,
            v_rest=v_rest,
            v_reset=v_reset,
            v_threshold=v_threshold,
            alpha=alpha,
        )
        batch = x.shape[0]
        spikes = x
        all_spikes = []

        for W in weights:
            n_out = W.shape[0]
            v = jnp.full((batch, n_out), v_rest)
            layer_spikes = []

            for _t in range(n_steps):
                current = spikes @ W.T
                v = v_rest + alpha * (v - v_rest) + current
                s = (v >= v_threshold).astype(jnp.float32)
                v = jnp.where(s > 0.5, v_reset, v)
                layer_spikes.append(s)

            all_spikes.append(jnp.stack(layer_spikes, axis=0))
            # The next layer sees the mean firing rate over time.
            spikes = all_spikes[-1].mean(axis=0, dtype=x.dtype)

        return all_spikes, v

    def jax_surrogate_loss(
        weights: list[jax.Array],
        x: jax.Array,
        targets: jax.Array,
        n_steps: int = 25,
        beta: float = 10.0,
        threshold: float = 1.0,
        surrogate_path: str = "custom_vjp",
    ) -> jax.Array:
        """Return the cross-entropy loss of a spiking network with a surrogate gradient.

        ``custom_vjp`` has hard spikes in the forward pass and the gradient of a fast
        sigmoid in the backward pass. ``legacy_stop_gradient`` is the older route, which
        adds up surrogate rates.

        Parameters
        ----------
        weights : list[jax.Array]
            One matrix of shape (outputs, inputs) for each layer.
        x : jax.Array
            Input of shape (batch, inputs), the same in every step.
        targets : jax.Array
            Target distribution of shape (batch, outputs of the last layer).
        n_steps : int, default=25
            Number of steps of each layer.
        beta : float, default=10.0
            Steepness of the surrogate.
        threshold : float, default=1.0
            A voltage that reaches it is a spike.
        surrogate_path : str, default="custom_vjp"
            One of ``JAX_SURROGATE_PATHS``.

        Returns
        -------
        jax.Array
            Mean loss of the batch. A :class:`ValueError` says which argument is not
            finite or does not fit the others.
        """
        weights, x, targets = _validate_surrogate_inputs(
            weights=weights,
            x=x,
            targets=targets,
            n_steps=n_steps,
            beta=beta,
            threshold=threshold,
            surrogate_path=surrogate_path,
        )

        if surrogate_path == "custom_vjp":
            return _jax_loss_with_custom_vjp_surrogate(
                weights=weights,
                x=x,
                targets=targets,
                n_steps=n_steps,
                beta=beta,
                threshold=threshold,
            )
        return _jax_loss_with_legacy_stop_gradient_surrogate(
            weights=weights,
            x=x,
            targets=targets,
            n_steps=n_steps,
            beta=beta,
            threshold=threshold,
        )

    def jax_surrogate_gradient_step(
        weights: list[jax.Array],
        x: jax.Array,
        targets: jax.Array,
        n_steps: int = 25,
        lr: float = 1e-3,
        beta: float = 10.0,
        threshold: float = 1.0,
        surrogate_path: str = "custom_vjp",
    ) -> tuple[list[jax.Array], float]:
        """Take one step of gradient descent on :func:`jax_surrogate_loss`.

        Parameters
        ----------
        weights : list[jax.Array]
            One matrix of shape (outputs, inputs) for each layer.
        x : jax.Array
            Input of shape (batch, inputs), the same in every step.
        targets : jax.Array
            Target distribution of shape (batch, outputs of the last layer).
        n_steps : int, default=25
            Number of steps of each layer.
        lr : float, default=1e-3
            Learning rate.
        beta : float, default=10.0
            Steepness of the surrogate.
        threshold : float, default=1.0
            A voltage that reaches it is a spike.
        surrogate_path : str, default="custom_vjp"
            One of ``JAX_SURROGATE_PATHS``.

        Returns
        -------
        tuple[list[jax.Array], float]
            The new weights and the loss before the step. A :class:`ValueError` says
            which argument is not finite or does not fit the others.
        """
        _validate_positive_finite_scalar("lr", lr)
        weights, x, targets = _validate_surrogate_inputs(
            weights=weights,
            x=x,
            targets=targets,
            n_steps=n_steps,
            beta=beta,
            threshold=threshold,
            surrogate_path=surrogate_path,
        )

        def loss_fn(ws: list[jax.Array]) -> jax.Array:
            return jax_surrogate_loss(
                weights=ws,
                x=x,
                targets=targets,
                n_steps=n_steps,
                beta=beta,
                threshold=threshold,
                surrogate_path=surrogate_path,
            )

        loss_val, grads = jax.value_and_grad(loss_fn)(weights)
        updated = [w - lr * g for w, g in zip(weights, grads)]
        return updated, float(loss_val)


else:
    # Without JAX each function says on use what is missing.

    def _jax_not_installed(*_args: Any, **_kwargs: Any) -> Any:
        raise ImportError(_NO_JAX) from _WHY_NO_JAX

    jax_vec_and = _jax_not_installed
    jax_popcount = _jax_not_installed
    jax_vec_mac = _jax_not_installed
    jax_lif_step = _jax_not_installed
    jax_forward_pass = _jax_not_installed
    jax_surrogate_loss = _jax_not_installed
    jax_surrogate_gradient_step = _jax_not_installed
