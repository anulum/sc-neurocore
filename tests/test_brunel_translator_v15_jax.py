# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The Brunel network on the JAX dense layer

"""The JAX variant of the Brunel network counts the spikes of the NumPy one."""

from __future__ import annotations

import pytest

pytest.importorskip("jax")

from tests.brunel_translator_support import BrunelParams

import snn_comparison


def test_the_jax_variant_fires_as_the_numpy_variant() -> None:
    """Both draw the same connections and the same events for a seed."""
    network = BrunelParams(n_exc=24, n_inh=6, conn_prob=0.25, sim_ms=40.0)
    on_jax = snn_comparison.run_v15_jax(network)
    with_numpy = snn_comparison.run_v20_vectorized_numpy(network)
    assert on_jax.status == "ok"
    assert on_jax.total_spikes == with_numpy.total_spikes > network.n_total
    assert on_jax.mean_rate_hz == with_numpy.mean_rate_hz
