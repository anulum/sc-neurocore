# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestIsiEntropyZeroRange from former test_variability_edge_cases.py

"""The entropy of the inter-spike intervals of regular trains."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.variability import isi_entropy


@pytest.mark.parametrize(("steps", "period"), [(100, 10), (2000, 20), (50_000, 7)])
def test_a_regular_train_has_no_entropy(steps: int, period: int) -> None:
    """Equal intervals give exactly 0, also late in a long train where times in seconds round."""
    train = np.zeros(steps)
    train[period // 2 :: period] = 1.0
    assert isi_entropy(train) == 0.0
