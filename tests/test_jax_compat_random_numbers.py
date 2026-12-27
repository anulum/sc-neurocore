# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the random numbers that the holonomic adapters draw with JAX

"""The random numbers that the holonomic adapters draw with JAX are the ones of JAX."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from sc_neurocore.adapters.holonomic import _jax_compat


def test_the_keys_and_the_draws_are_the_ones_of_jax() -> None:
    """The adapters add nothing of their own to the generator."""
    key = jax.random.PRNGKey(7)
    assert _jax_compat.HAS_JAX
    assert np.array_equal(_jax_compat.make_rng(7), key)
    carry, draw = _jax_compat.split_rng(_jax_compat.make_rng(7))
    assert np.array_equal(np.stack([carry, draw]), jax.random.split(key))
    assert np.array_equal(
        _jax_compat.uniform(draw, (5,), minval=-2.0, maxval=3.0),
        jax.random.uniform(draw, (5,), minval=-2.0, maxval=3.0),
    )
    assert np.array_equal(_jax_compat.normal(draw, (5,)), jax.random.normal(draw, (5,)))


def test_a_function_is_compiled_once_for_a_shape() -> None:
    """Python runs the body for the first call only; the second one is compiled."""
    traced: list[tuple[int, ...]] = []

    @_jax_compat.maybe_jit
    def doubled(values: Any) -> Any:
        traced.append(values.shape)
        return 2.0 * values

    for start in (0.0, 1.0):
        assert np.array_equal(doubled(start + np.arange(3.0)), 2.0 * (start + np.arange(3.0)))
    assert traced == [(3,)]
