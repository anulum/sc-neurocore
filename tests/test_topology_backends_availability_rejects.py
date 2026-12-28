# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (availability_rejects) from former test_topology_backends.py

"""Topology backend names and node indices that are refused."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.math.topology import (
    ollivier_ricci_curvature,
)
from tests.topology_backends_support import _complete


def test_invalid_backend_name_raises() -> None:
    """An unknown backend name is rejected."""
    with pytest.raises(ValueError, match="backend must be"):
        ollivier_ricci_curvature(_complete(3), 0, 1, backend="cuda")


def test_backend_param_preserves_index_validation() -> None:
    """Index validation holds for every backend."""
    with np.testing.assert_raises_regex(ValueError, "integer"):
        ollivier_ricci_curvature(_complete(3), True, 1, backend="python")
