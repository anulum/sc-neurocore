# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestGPUPack from former test_gpu_backend.py

"""Focused suite: TestGPUPack from former test_gpu_backend.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.accel.gpu_backend import (
    gpu_pack_bitstream,
    to_device,
    to_host,
    xp,
)


class TestGPUPack:
    """Packing bits into words."""

    def test_1d_roundtrip(self) -> None:
        """A short stream packs into one uint64 word."""
        bits = np.array([1, 0, 1, 1] + [0] * 60, dtype=np.uint8)
        packed = gpu_pack_bitstream(to_device(bits))
        host = to_host(packed)
        assert host.dtype == np.uint64
        assert host.shape == (1,)
        # bit0=1, bit1=0, bit2=1, bit3=1 -> 0b1101 = 13
        assert int(host[0]) == 13

    def test_2d_shape(self) -> None:
        """128 bits pack into two words per row."""
        bits = xp.zeros((4, 128), dtype=xp.uint8)
        packed = gpu_pack_bitstream(bits)
        assert packed.shape == (4, 2)  # 128/64 = 2 words

    def test_all_ones(self) -> None:
        """All ones pack to a full word."""
        bits = xp.ones(64, dtype=xp.uint8)
        packed = gpu_pack_bitstream(bits)
        assert int(to_host(packed)[0]) == (2**64 - 1)

    def test_all_zeros(self) -> None:
        """All zeros pack to zero."""
        bits = xp.zeros(64, dtype=xp.uint8)
        packed = gpu_pack_bitstream(bits)
        assert int(to_host(packed)[0]) == 0

    @pytest.mark.parametrize("value", [2, 256, -1, 0.9, np.nan])
    def test_what_is_no_bit_is_refused(self, value: float) -> None:
        """The packed words hold the bits that were given, or none."""
        with pytest.raises(ValueError, match="bits must contain only 0/1 bits"):
            gpu_pack_bitstream(to_device(np.array([1, value, 0])))

    @pytest.mark.parametrize("shape", [(0,), (2, 0)])
    def test_no_bits_are_packed_into_no_words(self, shape: tuple[int, ...]) -> None:
        """An empty stream is packed and not refused."""
        packed = to_host(gpu_pack_bitstream(to_device(np.zeros(shape, dtype=np.uint8))))
        assert packed.shape == shape
        assert packed.dtype == np.uint64
