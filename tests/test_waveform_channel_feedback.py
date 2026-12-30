# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Reconstruction of electrode samples in full waveform packets

"""Check complete waveform packets against known signals and an earlier recording."""

from importlib import import_module
from importlib.util import find_spec
import os
from pathlib import Path

from hypothesis import given
from hypothesis import strategies as st
import numpy as np
from numpy.typing import NDArray
import pytest

from sc_neurocore.spike_codec import WaveformCodec, probe_codec

_FULL = probe_codec("waveform", "full")
_BACKENDS = _FULL.backend_choices
_READERS = _BACKENDS + _FULL.decoder_only_backends


def _round_trip(values: NDArray[np.float32], bits: int) -> NDArray[np.float32]:
    """Require identical packets and samples from every available full writer and reader."""
    packets = set()
    for backend in _BACKENDS:
        packet, meta = WaveformCodec(quantize_bits=bits, backend=backend).compress(values)
        assert meta.n_spikes_detected == 0
        assert meta.compressed_bytes == len(packet)
        packets.add(packet)
    (packet,) = packets
    result = WaveformCodec.decompress(packet, backend="python")
    assert result.waveform is not None and result.waveform.shape == values.shape
    assert result.waveform.dtype == np.float32
    for backend in _READERS:
        decoded = WaveformCodec.decompress(packet, backend=backend)
        assert decoded.mode == "full" and not decoded.lossless_waveform
        assert decoded.spike_raster is not None and not np.any(decoded.spike_raster)
        assert decoded.waveform is not None
        np.testing.assert_array_equal(decoded.waveform, result.waveform, strict=True)
    return np.asarray(result.waveform, dtype=np.float32)


def test_full_writer_selection_and_previous_readers() -> None:
    """Exercise the probed writer and every installed reader on a clipped correction."""
    if reader_dir := os.environ.get("SC_NEUROCORE_WAVEFORM_READER_ROOT"):
        extension = import_module("sc_neurocore_engine.sc_neurocore_engine")
        assert extension.__file__ is not None
        assert Path(extension.__file__).resolve().is_relative_to(Path(reader_dir).resolve())
        assert _FULL.decoder_only_backends == ("rust",)
    writer = WaveformCodec(backend="auto", quantize_bits=2)
    values = np.array([[0, 0, 0, 0], [0.5, 1.5, 1.5, 1.0]], dtype=np.float32)
    packet, _ = writer.compress(values)
    assert packet == WaveformCodec(backend="python", quantize_bits=2).compress(values)[0]
    assert (writer.native_scope == "container") == ("rust" in _BACKENDS)
    assert probe_codec("waveform", "spike").backend_choices == _READERS
    if "rust" in _FULL.decoder_only_backends:
        assert writer.native_scope == "signal_kernels"
        assert any("channel feedback" in s for s in _FULL.diagnostics)
        with pytest.raises(ValueError, match="channel feedback"):
            WaveformCodec(backend="rust", mode="full")
    for backend in _READERS:
        result = WaveformCodec.decompress(packet, backend=backend)
        assert result.waveform is not None
        np.testing.assert_array_equal(result.waveform, [[0, 0, 0, 0], [0, 1, 2, 1]])


def test_reader_rejects_an_unknown_backend_before_processing_data() -> None:
    """Both discovery and decoding reject unsupported reader selections."""
    with pytest.raises(ValueError, match="backend must be one of"):
        WaveformCodec.decoder_scope("unknown")
    with pytest.raises(ValueError, match="backend must be one of"):
        WaveformCodec.decompress(b"", backend="unknown")


@pytest.mark.parametrize("channels", [1, 2, 64, 1024])
@pytest.mark.parametrize("bits", range(2, 9))
def test_substep_changes_reach_the_last_electrode(channels: int, bits: int) -> None:
    """The final sample follows the ramp even when adjacent increments round to zero."""
    values = np.zeros((47, channels), dtype=np.float32)
    values[16:32] = 7 + np.arange(channels, dtype=np.float32) / 8
    values[32:] = 3
    restored = _round_trip(values, bits)
    np.testing.assert_array_equal(restored[:16], values[:16])
    np.testing.assert_array_equal(restored[16:], np.broadcast_to(restored[16], (31, channels)))
    # The final partial block repeats the last complete mean. The ramp is
    # monotone, so the only additional error is float32 prefix summation.
    step = np.float32(7 / ((1 << (bits - 1)) - 1))
    expected = np.rint(values[16].astype(np.float64) / float(step)) * float(step)
    np.testing.assert_allclose(restored[-1], expected, rtol=channels * np.finfo(np.float32).eps)
    if bits == 4:
        np.testing.assert_array_equal(restored[-1], np.rint(values[16]))


@pytest.mark.parametrize(
    ("bits", "target", "expected"),
    [
        (2, [0.5, 1.5, 1.5, 1.0], [0.0, 1.0, 2.0, 1.0]),
        (2, [-0.5, -1.5, -1.5, -1.0], [0.0, -2.0, -2.0, -1.0]),
        (1, [1.0, 0.0, -1.0, -2.0], [0.0, 0.0, -1.0, -2.0]),
    ],
)
def test_bounded_codes_and_signed_half_steps(
    bits: int, target: list[float], expected: list[float]
) -> None:
    """The next electrode receives any remainder of a saturated correction."""
    values = np.array([[0.0] * len(target), target], dtype=np.float32)
    restored = _round_trip(values, bits)
    np.testing.assert_array_equal(restored, [[0.0] * len(target), expected])


@given(
    order=st.permutations(tuple(range(8))),
    bits=st.integers(1, 8),
    directions=st.lists(st.sampled_from((-1, 1)), min_size=1, max_size=6),
)
def test_channel_order_and_reversal_of_motion(
    order: list[int], bits: int, directions: list[int]
) -> None:
    """Predict the allowable change at each physical electrode on an exact unit grid."""
    half = 1 << (bits - 1)
    # The first channel fixes the step at one. Adjacent changes stay below
    # one step in either direction, regardless of the electrode ordering.
    change = max(half - 1, 1) + np.array([0, *order], dtype=np.float32) / 8
    values = np.full((2 * len(directions) + 1, len(change)), 256, np.float32)
    values[1::2] += np.asarray(directions, np.float32)[:, None] * change

    expected = np.empty_like(values)
    expected[0] = values[0]
    for t in range(1, len(values)):
        movement = 0
        for c in range(len(change)):
            previous = float(expected[t - 1, c])
            desired = round(float(values[t, c]) - previous)
            movement = min(max(desired, movement - half), movement + half - 1)
            expected[t, c] = previous + movement
    np.testing.assert_array_equal(_round_trip(values, bits), expected, strict=True)


def test_previous_full_packet_keeps_its_original_reconstruction() -> None:
    """Read the zlib packet from the earlier two-bit writer for [0.5, 1.5, 1.5, 1]."""
    packet = bytes.fromhex(
        "57464332000000020000000400000000300204000000000c000000020000000400000000"
        "000000120000000000000000000000000000000000000000002a00000002000000043f80"
        "00000000000000000000000000000000000078da6360000246060600000b000220f8b7d5"
    )
    for backend in _READERS:
        result = WaveformCodec.decompress(packet, backend=backend)
        assert result.mode == "full" and result.waveform is not None
        np.testing.assert_array_equal(result.waveform, [[0, 0, 0, 0], [0, 1, 1, 1]])


@pytest.mark.parametrize("rows", [1, 15, 16, 17, 257])
def test_silence_has_no_spatial_or_temporal_drift(rows: int) -> None:
    """Short rows, full blocks and the tail of a silent packet all reconstruct exactly."""
    silence = np.zeros((rows, 17), np.float32)
    np.testing.assert_array_equal(_round_trip(silence, 6), silence)


def test_small_neighbouring_details_survive_a_wide_array() -> None:
    """Per-electrode filtering preserves the alternating signal at a distant channel."""
    signs = np.tile([1.0, -1.0], 32).astype(np.float32)
    ramp = np.arange(64, dtype=np.float32) / np.float32(8)
    levels = np.float32(16) + signs[:, None] * ramp
    values = np.repeat(levels, 16, axis=0).astype(np.float32, copy=False)
    restored = _round_trip(values, 8)
    # The middle blocks lie away from both ends of the wavelet filter.
    amplitude = (restored[256:768:16, -1] - 16) * signs[16:48]
    assert np.all(amplitude > 7.0)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(("rows", "channels", "high"), [(16, 1, 5), (17, 1, 5), (32, 2, 15)])
def test_unrepresentable_block_mean_does_not_produce_a_packet(
    backend: str, rows: int, channels: int, high: int
) -> None:
    """Reject overflow even when the packet would contain just one initial sample."""
    values = np.zeros((rows, channels), np.float32)
    values[:high, 0] = np.finfo(np.float32).max / 4
    with pytest.raises(ValueError, match="non-finite.*background"):
        WaveformCodec(backend=backend).compress(values)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_large_finite_plateau_never_produces_an_unreadable_background(backend: str) -> None:
    """Block means fit, but the low-pass coefficients of a long plateau can overflow."""
    samples = np.zeros((131072, 1), dtype=np.float32)
    samples[: len(samples) // 3] = np.finfo(np.float32).max * np.float32(0.055)
    codec = WaveformCodec(backend=backend)
    if find_spec("pywt") is not None:
        with pytest.raises(ValueError, match="non-finite.*background"):
            codec.compress(samples)
    else:
        packet, _ = codec.compress(samples)
        for reader in _READERS:
            result = WaveformCodec.decompress(packet, backend=reader)
            assert result.waveform is not None and result.waveform.shape == samples.shape
            assert np.isfinite(result.waveform).all()


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(
    "rows", [[[0.0, 0.0], [2.0e38, 3.1e38], [0.0, 0.0]], [[1.1e38], [3.3e38], [0], [0], [0]]]
)
def test_unrepresentable_reconstruction_is_refused_at_write_time(
    backend: str, rows: list[list[float]]
) -> None:
    """Bounded codes can still overflow when added across channels or time."""
    with pytest.raises(ValueError, match="non-finite.*background"):
        WaveformCodec(backend=backend, quantize_bits=2).compress(np.array(rows, np.float32))
