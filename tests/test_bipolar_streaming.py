# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Numerical boundaries and bounded memory

"""Verify seeded bipolar MAC parity and measured bounded temporary memory."""

from __future__ import annotations
import tracemalloc
import json
from pathlib import Path
from typing import Any
import numpy as np
import pytest
from sc_neurocore.core.bipolar import bipolar_mac


def _dense_reference(
    x: np.ndarray[Any, Any], w: np.ndarray[Any, Any], length: int, seed: int
) -> np.ndarray[Any, Any]:
    rng = np.random.default_rng(seed)
    inputs = (rng.random((len(x), length)) < ((x + 1) / 2)[:, None]).astype(np.uint8)
    weights = (rng.random((*w.shape, length)) < ((w + 1) / 2)[:, :, None]).astype(np.uint8)
    return np.array(
        [(2 * (inputs == row).astype(np.float32).mean(axis=1) - 1).sum() for row in weights],
        dtype=np.float64,
    )


@pytest.mark.parametrize("length", [1, 3, 17, 1024])
def test_streamed_mac_matches_dense_seeded_reference(length: int) -> None:
    """Row-wise random generation preserves C-order bits and existing float32 reductions exactly."""
    rng = np.random.default_rng(12)
    x = rng.uniform(-1, 1, 5)
    w = rng.uniform(-1, 1, (4, 5))
    np.testing.assert_array_equal(
        bipolar_mac(x, w, length, seed=19), _dense_reference(x, w, length, 19)
    )


def test_mac_peak_workspace_is_independent_of_output_rows(tmp_path: Path) -> None:
    """A moderate real MAC stays below the dense three-dimensional random tensor allocation."""
    x = np.zeros(32)
    w = np.zeros((32, 32))
    tracemalloc.start()
    try:
        result = bipolar_mac(x, w, 4096)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert result.shape == (32,)
    (tmp_path / "memory.json").write_text(
        json.dumps({"peak_bytes": peak, "shape": [32, 32, 4096], "limit_bytes": 8 * 1024 * 1024})
    )
    assert peak < 8 * 1024 * 1024, peak
