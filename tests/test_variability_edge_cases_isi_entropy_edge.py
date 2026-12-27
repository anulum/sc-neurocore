# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestIsiEntropyEdge from former test_variability_edge_cases.py

"""The entropy of the inter-spike intervals of trains with too few of them."""

from __future__ import annotations

import numpy as np

from sc_neurocore.analysis.spike_stats.variability import isi_entropy


def test_fewer_than_two_intervals_have_no_entropy() -> None:
    """A silent train and a train with a single interval give NaN."""
    train = np.zeros(50)
    assert np.isnan(isi_entropy(train))
    train[[10, 20]] = 1.0
    assert np.isnan(isi_entropy(train))
