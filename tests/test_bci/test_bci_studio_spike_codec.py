# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSpikeCodec from former test_bci_studio.py

"""Focused suite: TestSpikeCodec from former test_bci_studio.py."""

from __future__ import annotations

import numpy as np
import unittest
from sc_neurocore.bci_studio.bci_studio import (
    SpikeCodec,
)


class TestSpikeCodec(unittest.TestCase):
    """Encoding, decoding and compression of the spike codec."""

    def setUp(self) -> None:
        """Create a spike codec."""
        self.codec = SpikeCodec()

    def test_encode_decode_roundtrip(self) -> None:
        """A spike train decodes to itself."""
        spikes = np.array([1, 1, 0, 0, 0, 1, 0, 1, 1, 1], dtype=np.uint8)
        encoded = self.codec.encode(spikes)
        decoded = self.codec.decode(encoded)
        np.testing.assert_array_equal(spikes, decoded)

    def test_a_list_or_tuple_gives_the_bytes_of_the_array(self) -> None:
        """The bytes are those of 4.3.0; an empty list encodes to no bytes."""
        expected = b"\x03\x00\x00\x00\x00\x01\x01\x02"
        for samples in ([0, 1, 1], (0, 1, 1), [False, True, True], [0.0, 1.0, 1.0]):
            self.assertEqual(self.codec.encode(samples), expected)
        self.assertEqual(self.codec.encode([]), b"")
        with self.assertRaisesRegex(ValueError, "binary values"):
            self.codec.encode([0, 2, 1])

    def test_empty_array(self) -> None:
        """An empty spike train encodes to no bytes."""
        spikes = np.array([], dtype=np.uint8)
        encoded = self.codec.encode(spikes)
        self.assertEqual(encoded, b"")

    def test_all_zeros(self) -> None:
        """An all-zero spike train decodes to itself."""
        spikes = np.zeros(100, dtype=np.uint8)
        encoded = self.codec.encode(spikes)
        decoded = self.codec.decode(encoded)
        np.testing.assert_array_equal(spikes, decoded)

    def test_all_ones(self) -> None:
        """An all-one spike train decodes to itself."""
        spikes = np.ones(100, dtype=np.uint8)
        encoded = self.codec.encode(spikes)
        decoded = self.codec.decode(encoded)
        np.testing.assert_array_equal(spikes, decoded)

    def test_compression_ratio_sparse(self) -> None:
        """A sparse spike train compresses."""
        spikes = np.zeros(1000, dtype=np.uint8)
        spikes[::100] = 1  # very sparse
        ratio = self.codec.compression_ratio(spikes)
        self.assertGreater(ratio, 1.0)

    def test_decode_returns_empty_for_truncated_header(self) -> None:
        """A truncated header decodes to an empty train."""
        # An RLE stream shorter than the 4-byte length header carries no spikes.
        self.assertEqual(self.codec.decode(b"\x00\x00").size, 0)

    def test_compression_ratio_of_empty_array_is_unity(self) -> None:
        """An empty spike train has a compression ratio of one."""
        # An empty spike array compresses to nothing, so the ratio is defined as 1.0.
        self.assertEqual(self.codec.compression_ratio(np.array([], dtype=np.uint8)), 1.0)

    def test_compression_ratio_dense(self) -> None:
        """A dense random train has a positive compression ratio."""
        rng = np.random.default_rng(42)
        spikes = rng.integers(0, 2, size=1000, dtype=np.uint8)
        ratio = self.codec.compression_ratio(spikes)
        self.assertGreater(ratio, 0)

    def test_long_runs_match_legacy_wire_bytes(self) -> None:
        """Keep split runs, transitions and both historical empty representations."""
        expected = b"\x00\x02\x00\x00\x01\xff\x01\x01\x00\xff\x00\x01"
        spikes = np.repeat([True, False], 256)
        self.assertEqual(self.codec.encode(spikes), expected)
        np.testing.assert_array_equal(
            self.codec.decode(expected), spikes.astype(np.uint8), strict=True
        )
        self.assertEqual(self.codec.encode(np.array([], dtype=bool)), b"")
        self.assertEqual(self.codec.decode(bytes(4)).size, 0)
        self.assertEqual(self.codec.decode(b"").size, 0)

    def test_refuse_invalid_runs_before_expansion(self) -> None:
        """Reject broken boundaries, nonbinary values and count mismatches."""
        for length, body in (
            (1, b"\x01"),
            (1, b"\x02\x01"),
            (1, b"\x00\x00\x01\x01"),
            (1, b"\x01\x02"),
            (2, b"\x01\x01"),
            (0, b"\x00\x01"),
            (1, b"\x01\x01\x00\x01"),
            (1, b"\x01\x01\x00"),
            (0xFFFFFFFF, b""),
        ):
            with self.subTest(length=length, body=body), self.assertRaises(ValueError):
                self.codec.decode(length.to_bytes(4, "little") + body)

    def test_refuse_nonbinary_spike_trains(self) -> None:
        """Do not truncate fractional spikes or mask off higher bits."""
        for spikes in (
            np.array([0, 2]),
            np.array([-1, 1]),
            np.array([0.5, 1.0]),
            np.array([0.0, np.nan]),
            np.array(["0", "1"]),
            np.array([[True, False]]),
        ):
            with self.subTest(spikes=spikes), self.assertRaises(ValueError):
                self.codec.encode(spikes)

    def test_refuse_kinds_that_are_no_real_numbers(self) -> None:
        """Complex, text and object samples are refused by their kind, also when they equal 0 and 1."""
        for samples in (np.array([1 + 0j, 0j]), ["0", "1"], np.array([0, 1], dtype=object)):
            with self.assertRaisesRegex(ValueError, "one-dimensional binary train"):
                self.codec.encode(samples)

    def test_refuse_more_samples_than_the_header_can_count(self) -> None:
        """The header has 32 bits for the count; a longer train is refused before it is read."""
        samples = np.broadcast_to(np.uint8(0), 2**32)
        with self.assertRaisesRegex(ValueError, "one-dimensional binary train"):
            self.codec.encode(samples)

    def test_missing_samples_cannot_become_spikes(self) -> None:
        """Reject missing observations regardless of the chosen fill value."""
        for fill in (0, 1, 255):
            spikes = np.ma.array(
                [0, 0, 1], dtype=np.uint8, mask=[False, True, False], fill_value=fill
            )
            with self.subTest(fill=fill), self.assertRaisesRegex(ValueError, "masked"):
                self.codec.encode(spikes)

    def test_complete_masked_array(self) -> None:
        """Preserve the wire bytes when every observation is present."""
        spikes = np.array([0, 1, 1], dtype=np.uint8)
        complete = np.ma.array(spikes, mask=False)
        self.assertEqual(self.codec.encode(complete), self.codec.encode(spikes))
