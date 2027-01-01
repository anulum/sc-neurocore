# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSparsifyTopK from former test_federated_sc.py

"""Focused suite: TestSparsifyTopK from former test_federated_sc.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.federated.federated_sc import (
    sparsify_topk,
)


class TestSparsifyTopK:
    """Keeping the k largest gradient entries."""

    def test_top_k_selects_largest(self) -> None:
        """The mask keeps the two largest magnitudes."""
        g = np.array([0.1, -0.5, 0.3, -0.8, 0.2])
        sparse, mask = sparsify_topk(g, k=2)
        assert mask[1] == 1  # |-0.5| is 2nd largest
        assert mask[3] == 1  # |-0.8| is largest
        assert np.count_nonzero(mask) == 2

    def test_sparse_preserves_values(self) -> None:
        """Kept entries keep their values."""
        g = np.array([0.1, 0.5, 0.3])
        sparse, mask = sparsify_topk(g, k=1)
        idx = np.argmax(mask)
        assert sparse[idx] == g[idx]

    def test_zero_entries(self) -> None:
        """Only k entries remain non-zero."""
        g = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        sparse, mask = sparsify_topk(g, k=2)
        assert np.count_nonzero(sparse) == 2

    def test_nothing_is_kept_for_a_k_of_zero(self) -> None:
        """A k of zero kept the whole gradient."""
        sparse, mask = sparsify_topk(np.array([1.0, -2.0, 3.0]), k=0)
        assert sparse.tolist() == [0.0, 0.0, 0.0] and mask.tolist() == [0, 0, 0]
        with pytest.raises(ValueError, match="k must not be negative, got -1"):
            sparsify_topk(np.array([1.0, -2.0, 3.0]), k=-1)

    def test_k_exceeds_length(self) -> None:
        """A k past the length keeps the whole gradient."""
        g = np.array([1.0, 2.0])
        sparse, mask = sparsify_topk(g, k=10)
        np.testing.assert_array_almost_equal(sparse, g)
