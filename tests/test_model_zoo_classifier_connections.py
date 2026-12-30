# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Reproducible connections of the three classifier builders

"""Exercise the public builders that replace loading a set of initial weights."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from sc_neurocore.model_zoo import dvs_gesture_classifier, mnist_classifier, shd_speech_classifier
from sc_neurocore.network import Network


@pytest.mark.parametrize(
    ("build", "shapes"),
    [
        (mnist_classifier, [(784, 128), (128, 10)]),
        (shd_speech_classifier, [(700, 256), (256, 256), (256, 20)]),
        (dvs_gesture_classifier, [(256, 256), (256, 11)]),
    ],
)
def test_rebuilding_a_classifier_reproduces_its_sparse_connections(
    build: Callable[[], Network], shapes: list[tuple[int, int]]
) -> None:
    """Check all seven projections, including the recurrent speech projection."""
    first, second = build(), build()
    assert [(p.source.n, p.target.n) for p in first.projections] == shapes
    for p, q in zip(first.projections, second.projections, strict=True):
        assert 0 < p.n_synapses < p.source.n * p.target.n
        np.testing.assert_array_equal(p.indptr, q.indptr)
        np.testing.assert_array_equal(p.indices, q.indices)
        np.testing.assert_array_equal(p.data, q.data)
        assert np.isfinite(p.data).all()
        assert not np.shares_memory(p.data, q.data)
