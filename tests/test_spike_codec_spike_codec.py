# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSpikeCodec from former test_spike_codec.py

"""Focused suite: TestSpikeCodec from former test_spike_codec.py."""

from __future__ import annotations

import struct

import numpy as np
import pytest
from sc_neurocore.spike_codec import (
    CompressionResult,
    SpikeCodec,
)


class TestSpikeCodec:
    """The spike codec's lossless and lossy round trips and its compression."""

    def test_roundtrip_lossless(self) -> None:
        """A lossless round trip returns the same spikes."""
        rng = np.random.RandomState(42)
        spikes = (rng.random((100, 20)) < 0.05).astype(np.int8)
        codec = SpikeCodec(mode="lossless")
        data, result = codec.compress(spikes)
        reconstructed = codec.decompress(data, 100, 20)
        np.testing.assert_array_equal(reconstructed, spikes)
        assert result.lossless

    def test_compression_ratio(self) -> None:
        """Sparse spikes compress by more than 5x."""
        rng = np.random.RandomState(42)
        spikes = (rng.random((1000, 50)) < 0.01).astype(np.int8)
        codec = SpikeCodec()
        _, result = codec.compress(spikes)
        assert result.compression_ratio > 5.0

    def test_empty_spikes(self) -> None:
        """An empty raster round-trips and reports no spikes."""
        spikes = np.zeros((100, 10), dtype=np.int8)
        codec = SpikeCodec()
        data, result = codec.compress(spikes)
        reconstructed = codec.decompress(data, 100, 10)
        np.testing.assert_array_equal(reconstructed, spikes)
        assert result.n_spikes == 0

    def test_dense_spikes(self) -> None:
        """A dense raster round-trips exactly."""
        spikes = np.ones((10, 5), dtype=np.int8)
        codec = SpikeCodec()
        data, result = codec.compress(spikes)
        reconstructed = codec.decompress(data, 10, 5)
        np.testing.assert_array_equal(reconstructed, spikes)

    def test_lossy_mode(self) -> None:
        """Lossy mode reports a non-lossless result."""
        rng = np.random.RandomState(42)
        spikes = (rng.random((100, 10)) < 0.1).astype(np.int8)
        codec = SpikeCodec(mode="lossy", timing_precision=5)
        _, result = codec.compress(spikes)
        assert not result.lossless

    def test_summary(self) -> None:
        """The summary reports the compression ratio."""
        r = CompressionResult(1000, 100, 10.0, 50, 10, 100, True)
        assert "10.0x" in r.summary()

    def test_varint_roundtrip(self) -> None:
        """Varint encoding round-trips each value."""
        for v in [0, 1, 127, 128, 16383, 16384, 1000000]:
            encoded = SpikeCodec._encode_varint(v)
            decoded, _ = SpikeCodec._decode_varint(encoded, 0)
            assert decoded == v

    def test_single_neuron(self) -> None:
        """A single-neuron raster round-trips exactly."""
        spikes = np.zeros((50, 1), dtype=np.int8)
        spikes[10, 0] = 1
        spikes[30, 0] = 1
        codec = SpikeCodec()
        data, _ = codec.compress(spikes)
        rec = codec.decompress(data, 50, 1)
        np.testing.assert_array_equal(rec, spikes)

    @pytest.mark.parametrize("backend", ["python", "auto"])
    @pytest.mark.parametrize(("spikes", "chosen"), [(3, "varint"), (4, "huffman")])
    def test_auto_entropy_changes_above_three_spikes_in_a_hundred_bins(
        self, backend: str, spikes: int, chosen: str
    ) -> None:
        """The automatic choice writes the packet of varint up to three percent, else of Huffman."""
        raster = np.zeros((100, 1), dtype=np.int8)
        raster[np.arange(spikes) * 7] = 1
        packets = {
            entropy: SpikeCodec(entropy=entropy, backend=backend).compress(raster)[0]
            for entropy in ("auto", "varint", "huffman")
        }
        assert packets["varint"] != packets["huffman"]
        assert packets["auto"] == packets[chosen]

    def test_lossy_quantization_reduces_time_dimension(self) -> None:
        """Lossy quantization reduces time dimension."""
        spikes = np.zeros((12, 2), dtype=np.int8)
        spikes[1, 0] = 1
        spikes[7, 1] = 1
        codec = SpikeCodec(mode="lossy", timing_precision=4, entropy="varint")
        data, result = codec.compress(spikes)
        reconstructed = codec.decompress(data, 12, 2)
        assert result.lossless is False
        assert reconstructed.shape == (12, 2)
        assert reconstructed[:, 0].sum() == 1
        assert reconstructed[:, 1].sum() == 1

    def test_varint_roundtrip_uint64_max(self) -> None:
        """Unsigned 64-bit boundary values round-trip cleanly with exact byte length."""
        max_u64 = (1 << 64) - 1
        encoded = SpikeCodec._encode_varint(max_u64)
        assert len(encoded) == 10
        decoded, next_pos = SpikeCodec._decode_varint(encoded + b"\x2a", 0)
        assert decoded == max_u64
        assert next_pos == 10

    @pytest.mark.parametrize(
        ("payload", "pos", "match"),
        [
            (b"", 0, "out of range"),
            (b"\x01", -1, "out of range"),
            (b"\x01", 1, "out of range"),
            (b"\x01", True, "non-boolean integer"),
            (b"\x01", False, "non-boolean integer"),
            (b"\x80", 0, "truncated"),
            (b"\x80\x80", 0, "truncated"),
            (b"\x80\x00", 0, "nonminimal"),
            (b"\x80" * 9 + b"\x02", 0, "exceeds uint64"),
            (b"\x80" * 10 + b"\x01", 0, "exceeds uint64"),
        ],
    )
    def test_decode_varint_refuses_malformed_inputs(
        self, payload: bytes, pos: int, match: str
    ) -> None:
        """Malformed, truncated, non-minimal, out-of-range, or overflowing varints are refused."""
        with pytest.raises(ValueError, match=match):
            SpikeCodec._decode_varint(payload, pos)

    @pytest.mark.parametrize("bad_value", [-1, True, False, 1 << 64])
    def test_encode_varint_refuses_invalid_values(self, bad_value: int | bool) -> None:
        """Varint encoding refuses negative integers, booleans, and values exceeding uint64."""
        with pytest.raises(ValueError, match="uint64"):
            SpikeCodec._encode_varint(bad_value)

    @pytest.mark.parametrize("bad_type", [3.7, "12", None])
    def test_varint_encoders_refuse_non_integer_types(self, bad_type: object) -> None:
        """Both varint encoders enforce operator.index instead of truncating floats or strings."""
        from typing import Any
        from sc_neurocore.spike_codec.isi_packet import encode_varint

        untyped: Any = bad_type
        with pytest.raises(TypeError):
            SpikeCodec._encode_varint(untyped)
        with pytest.raises(TypeError):
            encode_varint(untyped)

    @pytest.mark.parametrize("backend", ["python", "auto"])
    def test_a_packet_holds_numbers_up_to_uint32(self, backend: str) -> None:
        """Both readers take the largest number for a count of events and refuse the next one."""
        from sc_neurocore.spike_codec.isi_packet import encode_varint

        largest = encode_varint((1 << 32) - 1)
        assert largest == b"\xff\xff\xff\xff\x0f"
        codec = SpikeCodec(entropy="varint", backend=backend)
        header = struct.pack("!II", 8, 1)
        with pytest.raises(ValueError, match="event count exceeds"):
            codec.decompress(header + largest, 8, 1)
        with pytest.raises(ValueError, match="varint exceeds uint32"):
            codec.decompress(header + largest[:4] + b"\x10", 8, 1)

        for bad_value in (-1, True, False, 1 << 32):
            with pytest.raises(ValueError, match="uint32"):
                encode_varint(bad_value)

    @pytest.mark.parametrize("bad_precision", [True, False])
    def test_timing_precision_refuses_booleans(self, bad_precision: bool) -> None:
        """Boolean timing_precision values are refused instead of coerced to 0 or 1."""
        with pytest.raises(ValueError, match="timing_precision"):
            SpikeCodec(mode="lossy", timing_precision=bad_precision)
        codec = SpikeCodec(mode="lossy", timing_precision=2)
        codec.timing_precision = bad_precision
        with pytest.raises(ValueError, match="timing_precision must be a positive integer"):
            codec.compress(np.eye(10, dtype=np.int8))
