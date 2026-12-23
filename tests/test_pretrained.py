# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for pretrained weight loading

"""Tests of the fixed initial weights that ``load_pretrained`` sets."""

from __future__ import annotations

import numpy as np
import pytest

from scipy import stats

from sc_neurocore.model_zoo.pretrained import load_pretrained
from sc_neurocore.network import Network


def test_load_mnist_returns_network() -> None:
    """The function returns a complete network."""
    net = load_pretrained("mnist")
    assert isinstance(net, Network)
    assert len(net.populations) >= 3


def test_mnist_weight_shapes() -> None:
    """The two projections join 784, 128 and 10 neurons."""
    net = load_pretrained("mnist")
    # input->hidden: 784->128, hidden->output: 128->10
    proj_ih = net.projections[0]
    proj_ho = net.projections[1]
    assert proj_ih.source.n == 784
    assert proj_ih.target.n == 128
    assert proj_ho.source.n == 128
    assert proj_ho.target.n == 10


@pytest.mark.parametrize("name", ["mnist", "shd", "dvs_gesture"])
def test_the_weights_are_the_initial_ones_and_not_trained(name: str) -> None:
    """Each matrix is still uniform within half the Glorot limit, as the pages say.

    Training moves weights out of that shape. When trained weights replace these files, this
    test fails, and the documentation has to be changed with it.
    """
    for projection in load_pretrained(name).projections:
        limit = 0.5 * np.sqrt(6 / (projection.source.n + projection.target.n))
        assert projection.data.size == projection.source.n * projection.target.n
        assert np.abs(projection.data).max() <= limit
        fit = stats.kstest(projection.data, stats.uniform(-limit, 2 * limit).cdf)
        assert fit.pvalue > 0.01


def test_network_runs_after_loading() -> None:
    """The loaded weights carry the input through to the output neurons."""
    net = load_pretrained("dvs_gesture")
    net.run(0.02, dt=0.001)
    assert net.spike_monitors[0].count > 0


def test_unknown_name_raises() -> None:
    """A name without a weight file is refused."""
    with pytest.raises(ValueError, match="Unknown pretrained model"):
        load_pretrained("nonexistent_model_xyz")
