# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSIMDBernoulliEncode from former test_engine_v3_bitstream_kernels.py

"""Focused suite: TestSIMDBernoulliEncode from former test_engine_v3_bitstream_kernels.py."""

from __future__ import annotations

import numpy as np
from tests.engine_requirement import require_engine

require_engine()
import sc_neurocore_engine as v3


class TestSIMDBernoulliEncode:
    """Verify SIMD Bernoulli encoder statistical correctness and determinism."""

    def test_batch_encode_statistics(self) -> None:
        """Encoded streams match their probabilities within 0.03."""
        probs = np.array([0.25, 0.75], dtype=np.float64)
        packed = v3.batch_encode_numpy(probs, length=10_000, seed=42)
        pc0 = sum(int(w).bit_count() for w in packed[0])
        pc1 = sum(int(w).bit_count() for w in packed[1])
        assert abs(pc0 / 10_000 - 0.25) < 0.03
        assert abs(pc1 / 10_000 - 0.75) < 0.03

    def test_a_stream_holds_the_full_probability(self) -> None:
        """Eight binary places turned 0.0039 into no ones at all and 0.999 into 255/256."""
        probs = np.array([0.0039, 0.1, 0.35, 0.999], dtype=np.float64)
        length = 1 << 20
        packed = v3.batch_encode_numpy(probs, length=length, seed=42)
        measured = np.bitwise_count(packed).sum(axis=1) / length
        deviation = np.sqrt(probs * (1.0 - probs) / length)
        assert np.all(np.abs(measured - probs) < 5.0 * deviation), measured

    def test_batch_encode_determinism(self) -> None:
        """Batch encoding is deterministic."""
        probs = np.array([0.15, 0.35, 0.55, 0.75], dtype=np.float64)
        a = v3.batch_encode_numpy(probs, length=1024, seed=1234)
        b = v3.batch_encode_numpy(probs, length=1024, seed=1234)
        np.testing.assert_array_equal(a, b)

    def test_dense_fast_correctness(self) -> None:
        """A stronger input gives a larger output."""
        layer = v3.DenseLayer(16, 8, 1024, seed=42)
        low = np.mean(layer.forward_fast([0.1] * 16, seed=22))
        high = np.mean(layer.forward_fast([0.9] * 16, seed=22))
        assert high > low
