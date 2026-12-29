# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Automatic backend of the dimensionality reductions

"""The automatic backend of the reductions is NumPy."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.testing as npt
from sc_neurocore.analysis.spike_stats.dimensionality import (
    factor_analysis,
    spike_train_pca,
)
from tests.spike_stats_dimensionality_support import (
    _trains,
)


def test_auto_uses_numpy_reference() -> None:
    """The auto backend gives exactly the python result for PCA and factor analysis."""
    # auto resolves to the NumPy/LAPACK path (fastest for dense eigendecomposition)
    cases: list[
        tuple[Callable[..., tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]], tuple[Any, ...]]
    ] = [
        (spike_train_pca, (_trains(), 3, 10)),
        (factor_analysis, (_trains(5), 2, 10, 30)),
    ]
    for fn, args in cases:
        a = fn(*args, backend="auto")
        p = fn(*args, backend="python")
        npt.assert_array_equal(a[0], p[0])
        npt.assert_array_equal(a[1], p[1])
