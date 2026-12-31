# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — VectorizedSCLayer validation contracts

"""Verify constructor, input, packed-tail, and exported-payload validation."""

from pathlib import Path

import numpy as np
import pytest
import scipy

from sc_neurocore.layers.vectorized_layer import (
    VectorizedSCLayer,
    _as_float_array,
    _mask_unused_tail_bits,
)
from tests.studio_linked_installation import linked_installation, run_in_installation


def test_vectorized_reject_zero_inputs() -> None:
    """A layer without inputs is refused."""
    with pytest.raises(ValueError, match="n_inputs must be >= 1"):
        VectorizedSCLayer(n_inputs=0, n_neurons=2, length=16)


def test_vectorized_reject_zero_neurons() -> None:
    """A layer without neurons is refused."""
    with pytest.raises(ValueError, match="n_neurons must be >= 1"):
        VectorizedSCLayer(n_inputs=2, n_neurons=0, length=16)


def test_vectorized_reject_zero_length() -> None:
    """A stream without bits is refused."""
    with pytest.raises(ValueError, match="length must be >= 1"):
        VectorizedSCLayer(n_inputs=2, n_neurons=2, length=0)


def test_vectorized_reject_nan_input() -> None:
    """An input that is no number is refused."""
    layer = VectorizedSCLayer(n_inputs=2, n_neurons=2, length=16)
    with pytest.raises(ValueError, match="NaN or Inf"):
        layer.forward([float("nan"), 0.5])


def test_vectorized_reject_out_of_range_input() -> None:
    """An input above one is no probability and is refused."""
    layer = VectorizedSCLayer(n_inputs=2, n_neurons=2, length=16)
    with pytest.raises(ValueError, match="probabilities must be in"):
        layer.forward([1.5, 0.5])


def test_vectorized_rejects_unknown_sc_mode() -> None:
    """Unknown modes fail closed rather than silently using AND semantics."""
    with pytest.raises(ValueError, match="sc_mode"):
        VectorizedSCLayer(n_inputs=2, n_neurons=1, sc_mode="ternary")


def test_vectorized_sparse_mode_requires_scipy_sparse_support(tmp_path: Path) -> None:
    """An installation whose SciPy lacks its sparse package refuses a sparse layer, not a dense one."""
    source = linked_installation(tmp_path, real_files=[])
    committed = Path(scipy.__file__).parent
    incomplete = source / "scipy"
    incomplete.mkdir()
    for entry in committed.iterdir():
        if entry.name not in {"sparse", "__pycache__"}:
            (incomplete / entry.name).symlink_to(entry)
    libraries = committed.with_name("scipy.libs")
    if libraries.is_dir():
        (source / libraries.name).symlink_to(libraries)
    script = """
import json
from sc_neurocore.layers.vectorized_layer import VectorizedSCLayer
VectorizedSCLayer(n_inputs=4, n_neurons=8)
try:
    VectorizedSCLayer(n_inputs=4, n_neurons=8, sparse=True)
except ImportError as error:
    print(json.dumps({"refused": str(error)}))
"""
    answer = run_in_installation(source, script)
    assert answer == {"refused": "scipy is required for sparse=True"}


def test_mask_unused_tail_bits_masks_partial_final_word() -> None:
    """A non-word-aligned length zeroes unused high bits without mutating input."""
    packed = np.array([0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF], dtype=np.uint64)
    masked = _mask_unused_tail_bits(packed, length=64 + 4)
    assert masked[-1] == np.uint64((1 << 4) - 1)
    assert masked[0] == np.uint64(0xFFFFFFFFFFFFFFFF)
    assert packed[-1] == np.uint64(0xFFFFFFFFFFFFFFFF)


def test_as_float_array_rejects_non_finite_values() -> None:
    """An array with an infinite or missing value is refused."""
    with pytest.raises(ValueError, match="NaN or Inf"):
        _as_float_array([1.0, np.nan], "weight")


def test_from_exported_weights_validates_payload() -> None:
    """A damaged export of weights builds no layer."""
    with pytest.raises(ValueError, match="must contain a 'weight'"):
        VectorizedSCLayer.from_exported_weights({})
    with pytest.raises(ValueError, match="2-D matrix"):
        VectorizedSCLayer.from_exported_weights({"weight": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="must be 'unipolar' or 'bipolar'"):
        VectorizedSCLayer.from_exported_weights({"weight": [[0.5, 0.5]], "encoding": "ternary"})
    with pytest.raises(ValueError, match=r"bipolar exported weights must be in \[-1, 1\]"):
        VectorizedSCLayer.from_exported_weights({"weight": [[2.0, 0.0]], "encoding": "bipolar"})
    with pytest.raises(ValueError, match=r"unipolar exported weights must be in \[0, 1\]"):
        VectorizedSCLayer.from_exported_weights({"weight": [[2.0, 0.0]], "encoding": "unipolar"})
