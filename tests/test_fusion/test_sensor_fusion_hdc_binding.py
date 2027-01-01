# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestHDCBinding from former test_sensor_fusion.py

"""Focused suite: TestHDCBinding from former test_sensor_fusion.py."""

from __future__ import annotations

from typing import Any

import numpy as np
from sc_neurocore.fusion.sensor_fusion import (
    EventStream,
    HDCBinding,
    SensorModality,
)
from sensor_fusion_support import (
    _make_stream,
)


class TestHDCBinding:
    """Hypervectors, binding and bundling for sensor streams."""

    def test_hypervector_dimension(self) -> None:
        """A hypervector has the configured dimension."""
        hdc = HDCBinding(dim=2048)
        hv = hdc.get_hypervector("dvs")
        assert len(hv) == 2048

    def test_hypervector_deterministic(self) -> None:
        """A name gives the same hypervector every time."""
        hdc = HDCBinding(dim=512, seed=42)
        a = hdc.get_hypervector("test")
        b = hdc.get_hypervector("test")
        np.testing.assert_array_equal(a, b)

    def test_bind_is_self_inverse(self) -> None:
        """Binding twice with the same vector recovers the original."""
        hdc = HDCBinding(dim=1024, seed=42)
        a = hdc.get_hypervector("a")
        b = hdc.get_hypervector("b")
        bound = hdc.bind(a, b)
        unbound = hdc.bind(bound, b)
        np.testing.assert_array_equal(unbound, a)

    def test_bundle_majority_vote(self) -> None:
        """Bundling takes the bitwise majority."""
        hdc = HDCBinding(dim=1024, seed=42)
        a = np.ones(1024, dtype=np.uint8)
        b = np.ones(1024, dtype=np.uint8)
        c = np.zeros(1024, dtype=np.uint8)
        result = hdc.bundle([a, b, c])
        assert np.sum(result) == 1024  # majority is 1

    def test_bundle_empty_returns_zero_hypervector(self) -> None:
        """Bundling nothing gives the zero hypervector."""
        hdc = HDCBinding(dim=64)
        result = hdc.bundle([])
        assert result.shape == (64,)
        assert np.sum(result) == 0

    def test_similarity_identical(self) -> None:
        """A hypervector has similarity one with itself."""
        hdc = HDCBinding(dim=512, seed=42)
        a = hdc.get_hypervector("x")
        assert hdc.similarity(a, a) == 1.0

    def test_similarity_random_near_half(self) -> None:
        """Two random hypervectors have similarity near one half."""
        hdc = HDCBinding(dim=4096, seed=42)
        a = hdc.get_hypervector("x")
        b = hdc.get_hypervector("y")
        sim = hdc.similarity(a, b)
        assert 0.3 < sim < 0.7

    def test_encode_stream(self) -> None:
        """A stream encodes as a byte hypervector of the configured dimension."""
        hdc = HDCBinding(dim=1024, seed=42)
        s = _make_stream(SensorModality.DVS, 50, seed=0)
        hv = hdc.encode_stream(s)
        assert len(hv) == 1024
        assert hv.dtype == np.uint8

    def test_different_modalities_different_encoding(self) -> None:
        """The same events encode differently for different modalities."""
        hdc = HDCBinding(dim=1024, seed=42)
        s1 = _make_stream(SensorModality.DVS, 50, seed=0)
        s2 = _make_stream(SensorModality.COCHLEA, 50, seed=0)
        hv1 = hdc.encode_stream(s1)
        hv2 = hdc.encode_stream(s2)
        assert not np.array_equal(hv1, hv2)

    def test_codes_follow_the_events_of_every_channel(self) -> None:
        """Streams with many events in common are similar, others are not."""
        hdc = HDCBinding(dim=4096)
        times = np.arange(40.0)

        def code(channels: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
            return hdc.encode_stream(
                EventStream(SensorModality.DVS, times, channels, np.ones(40)), num_channels=64
            )

        base = np.arange(40) + 20
        changed = base.copy()
        changed[:8] = 3
        same = hdc.similarity(code(base), code(base))
        near = hdc.similarity(code(base), code(changed))
        far = hdc.similarity(code(base), code(np.full(40, 3)))
        assert same == 1.0
        assert 0.7 < near < 0.95
        assert 0.45 < far < 0.55

    def test_a_code_does_not_depend_on_what_was_asked_before(self) -> None:
        """Two encoders with one seed agree on every name, and another seed gives another code."""
        first, second = HDCBinding(seed=7), HDCBinding(seed=7)
        first.get_hypervector("other")
        np.testing.assert_array_equal(first.get_hypervector("a"), second.get_hypervector("a"))
        assert first.similarity(first.get_hypervector("a"), HDCBinding().get_hypervector("a")) < 0.6

    def test_a_stream_without_events_has_the_code_of_its_modality(self) -> None:
        """Nothing seen leaves only the name of the sensor."""
        hdc = HDCBinding()
        none = np.zeros(0)
        code = hdc.encode_stream(EventStream(SensorModality.TACTILE, none, none, none))
        np.testing.assert_array_equal(code, hdc.get_hypervector("tactile"))
