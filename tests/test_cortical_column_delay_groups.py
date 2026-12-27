# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — what the delay groups of the cortical column bring to each cell
"""The synapses of a column bring the same charge, however its delays are grouped and stored."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.network.cortical_column import (
    CONN_PROBS,
    POPULATIONS,
    TAU_SYN,
    V_TH,
    CorticalColumn,
)

#: Step in milliseconds.
DT = 0.1


def _charge_of_a_volley(column: CorticalColumn) -> np.ndarray:
    """Let every cell spike once and return what the synapses add to the current of each cell."""
    for name in POPULATIONS:
        column.v[name][:] = V_TH + 1.0
    total = np.zeros(column.n_total)
    spikes = 0
    # The longest delay is 40 steps, and without a background no cell spikes again.
    for _ in range(60):
        before = np.concatenate([column.i_syn[name] for name in POPULATIONS])
        spikes += sum(int(fired.sum()) for fired in column.step(DT).values())
        after = np.concatenate([column.i_syn[name] for name in POPULATIONS])
        total += after - before * np.exp(-DT / TAU_SYN)
    assert spikes == column.n_total
    return total


@pytest.mark.parametrize("bins", [1, 5, 1000], ids=["one", "five", "more than fill"])
@pytest.mark.parametrize("seed", [3, 42])
def test_a_volley_brings_the_charge_of_the_published_probabilities(bins: int, seed: int) -> None:
    """Each cell receives one weight for each of its synapses, whichever matrices hold them.

    With the seed 3 a pair of small populations has no synapse at all. Of the thousand delay groups
    many stay empty.
    """
    charges = []
    for stacked in (False, True):
        column = CorticalColumn(
            scale=0.02,
            bg_rate=0.0,
            scale_correction=False,
            n_delay_bins=bins,
            use_block_csr=stacked,
            seed=seed,
            backend="python",
        )
        charges.append(_charge_of_a_volley(column))
    np.testing.assert_allclose(charges[1], charges[0], rtol=2e-6, atol=1e-2)
    weight = np.array([column.w_i if name.endswith("i") else column.w_e for name in POPULATIONS])
    sizes = np.array([column.sizes[name] for name in POPULATIONS])
    weights = np.tile(weight, (len(POPULATIONS), 1))
    weights[POPULATIONS.index("L23e"), POPULATIONS.index("L4e")] = column.w_l4_to_l23e
    expected = (weights * CONN_PROBS * sizes).sum(axis=1)
    deviation = np.sqrt((weights**2 * CONN_PROBS * (1.0 - CONN_PROBS) * sizes).sum(axis=1) / sizes)
    ends = np.cumsum(sizes)[:-1]
    measured = np.array([part.mean() for part in np.split(charges[1], ends)])
    assert np.all(np.abs(measured - expected) < 5.0 * deviation)
