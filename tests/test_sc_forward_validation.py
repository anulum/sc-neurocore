# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestValidation from former test_sc_forward.py

"""Focused suite: TestValidation from former test_sc_forward.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.accel import (
    available_backends,
    sc_forward,
    sc_forward_numpy,
)

BACKENDS = [name for name, found in available_backends().items() if found]


class TestValidation:
    """Shape and range validation of the NumPy reference."""

    def test_non_positive_length(self) -> None:
        """A length that is not positive is rejected."""
        with pytest.raises(ValueError, match="length must be positive"):
            sc_forward_numpy(np.zeros((1, 1, 1), dtype=np.uint64), np.zeros(1), 0)

    def test_weights_not_3d(self) -> None:
        """Weights that are not 3-D are rejected."""
        with pytest.raises(ValueError, match="must be 3-D"):
            sc_forward_numpy(np.zeros((1, 1), dtype=np.uint64), np.zeros(1), 64)

    def test_word_count_mismatch(self) -> None:
        """A packed word count that does not fit the length is rejected."""
        with pytest.raises(ValueError, match="ceil"):
            sc_forward_numpy(np.zeros((1, 1, 5), dtype=np.uint64), np.zeros(1), 64)

    def test_input_length_mismatch(self) -> None:
        """Inputs of the wrong length are rejected."""
        with pytest.raises(ValueError, match="length n_in"):
            sc_forward_numpy(np.zeros((1, 2, 1), dtype=np.uint64), np.zeros(3), 64)

    @pytest.mark.parametrize("probability", [1.5, -0.5, np.nan])
    def test_probability_out_of_range(self, probability: float) -> None:
        """A probability outside [0, 1] is rejected, and so is one that is no number."""
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            sc_forward_numpy(np.zeros((1, 2, 1), dtype=np.uint64), np.array([0.5, probability]), 64)

    @pytest.mark.parametrize("probability", [0.0, 1.0])
    def test_the_ends_of_the_range_are_probabilities(self, probability: float) -> None:
        """An input that never or always fires passes its weight on as it is."""
        weights = np.array([[[2**64 - 1]], [[0]]], dtype=np.uint64)
        assert sc_forward_numpy(weights, np.array([probability]), 64).tolist() == [probability, 0]

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_weights_that_were_not_packed(self, backend: str) -> None:
        """Every backend refuses fractions and Booleans, in an array and in a list; signed words keep their bits."""
        words = np.array([[[-1]], [[1]]], dtype=np.int64)
        expected = [1.0, 1 / 64]
        assert sc_forward(words, np.ones(1), length=64, backend=backend).tolist() == expected
        listed = [[[2**64 - 1]], [[1]]]
        assert sc_forward(listed, np.ones(1), length=64, backend=backend).tolist() == expected
        for weights in (np.full((1, 1, 1), 0.5), [[[0.5]]], np.ones((1, 1, 1), dtype=np.bool_)):
            with pytest.raises(TypeError, match="weights_packed must be integers"):
                sc_forward(weights, np.ones(1), length=64, backend=backend)
