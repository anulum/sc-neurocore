# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for GPU backend contracts

"""Contracts for GPU backend CPU fallback packing and vector operations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter


def test_gpu_backend_import_without_cupy_selects_numpy_fallback(tmp_path: Path) -> None:
    """Without CuPy, whichever build of it would fit this host, the arrays are NumPy's."""
    builds = ["cupy", "cupy-cuda11x", "cupy-cuda12x", "cupy-cuda13x"]
    python = reduced_interpreter(tmp_path / "plain", withheld=builds)
    answer = run_in_reduced_interpreter(
        python,
        """
import json
import numpy
from sc_neurocore.accel import gpu_backend
values = gpu_backend.xp.arange(3)
print(json.dumps({
    "cupy": gpu_backend.HAS_CUPY,
    "values": values.tolist(),
    "numpy": isinstance(values, numpy.ndarray),
}))
""",
    )
    assert answer == {"cupy": False, "values": [0, 1, 2], "numpy": True}


def test_gpu_pack_bitstream_pads_1d_and_2d_inputs() -> None:
    """Three bits fill one word, for one stream and for each of two."""
    from sc_neurocore.accel.gpu_backend import gpu_pack_bitstream

    packed_1d = gpu_pack_bitstream(np.array([1, 0, 1], dtype=np.uint8))
    packed_2d = gpu_pack_bitstream(np.array([[1, 0, 1], [0, 1, 0]], dtype=np.uint8))

    assert packed_1d.shape == (1,)
    assert packed_2d.shape == (2, 1)


def test_gpu_pack_bitstream_rejects_3d_input() -> None:
    """A stack of matrices has no single way to be packed."""
    from sc_neurocore.accel.gpu_backend import gpu_pack_bitstream

    with pytest.raises(ValueError, match="Expected 1-D or 2-D"):
        gpu_pack_bitstream(np.zeros((2, 3, 4), dtype=np.uint8))


def test_gpu_backend_cpu_transfer_and_vector_ops_preserve_contracts() -> None:
    """Values survive the way to the device and back, and the word operations count their bits."""
    from sc_neurocore.accel.gpu_backend import gpu_popcount
    from sc_neurocore.accel.gpu_backend import gpu_vec_and
    from sc_neurocore.accel.gpu_backend import to_device
    from sc_neurocore.accel.gpu_backend import to_host

    values = np.array([0xF0F0, 0x00FF], dtype=np.uint64)
    device_values = to_device(values)

    np.testing.assert_array_equal(to_host(device_values), values)
    np.testing.assert_array_equal(gpu_vec_and(values, values), values)
    np.testing.assert_array_equal(gpu_popcount(values), np.array([8, 8], dtype=np.uint32))
