# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Raster configuration and packet comparisons

"""Exercise the synthetic comparison on real raster packets."""

import re

import numpy as np
import pytest

from examples.codec_benchmark import Scenario, benchmark_codec, compare, print_table, verify_pair
from sc_neurocore.spike_codec import SpikeCodec, list_codecs, probe_codec


def test_lossy_packet_cannot_win_the_lossless_comparison() -> None:
    """A shorter packet that collapses event times must fail before ranking."""
    spikes = (np.random.default_rng(42).random((120, 12)) < 0.4).astype(np.int8)
    lossy = SpikeCodec(mode="lossy", timing_precision=5)
    encoded, _ = lossy.compress(spikes)
    exact = benchmark_codec(SpikeCodec(), spikes, "isi")
    assert len(encoded) < exact["compressed_bytes"]
    assert exact["ratio"] == spikes.size / (8 * exact["compressed_bytes"])
    with pytest.raises(AssertionError, match="Arrays are not equal"):
        benchmark_codec(lossy, spikes, "isi")
    failed = exact.copy()
    failed["compressed_bytes"] = len(encoded)
    failed["lossless"] = bool(np.array_equal(lossy.decompress(encoded, *spikes.shape), spikes))
    with pytest.raises(ValueError, match="verified lossless"):
        print_table([exact, failed], "Different time grids")


def test_silent_raster_cannot_disguise_a_lossy_mode() -> None:
    """Collapsing five silent samples to one can leave every decoded cell unchanged."""
    spikes = np.zeros((120, 12), dtype=np.int8)
    lossy = SpikeCodec(mode="lossy", timing_precision=5)
    packet, info = lossy.compress(spikes)
    assert not info.lossless
    np.testing.assert_array_equal(lossy.decompress(packet, *spikes.shape), spikes, strict=True)
    with pytest.raises(ValueError, match="lossless mode"):
        benchmark_codec(lossy, spikes, "isi")
    with pytest.raises(ValueError, match="lossless mode"):
        benchmark_codec(lossy, spikes, "isi", reference=packet)
    exact = SpikeCodec()
    assert benchmark_codec(exact, spikes, "isi")["lossless"]
    for first, second in ((lossy, exact), (exact, lossy), (lossy, lossy)):
        with pytest.raises(ValueError, match="lossless mode"):
            verify_pair(first, second, spikes)


def test_configuration_is_independent_of_packet_size_and_label(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """ISI and streaming tie on this raster even when the requested route differs."""
    spikes = (np.arange(30) % 2 == 0).astype(np.int8)[:, None]
    compare(Scenario("Uncorrelated neuromorphic-looking label", 30000, 5), spikes, "python")
    report = capsys.readouterr().out
    assert "Smallest lossless packet (32 bytes): isi, streaming" in report
    assert "Configuration heuristic (5 ms target): isi" in report
    assert "30x1 at 30000 Hz, 15 spikes (50.000% occupancy)" in report
    assert report.count("python") == 5


@pytest.mark.parametrize(
    ("target", "correlated", "hardware", "expected"),
    [
        (5, False, False, "predictive"),
        (5, True, False, "delta"),
        (1, True, False, "streaming"),
        (1, True, True, "aer"),
    ],
)
def test_explicit_constraints_choose_the_recommended_route(
    target: int, correlated: bool, hardware: bool, expected: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exercise priority of event routing, short frames, correlation and channel count."""
    spikes = (np.arange(43 * 128).reshape(43, 128) % 53 == 0).astype(np.int8)
    compare(Scenario("Raster", 20000, target, correlated, hardware), spikes, "auto")
    assert f"Configuration heuristic ({target} ms target): {expected}" in capsys.readouterr().out


def test_comparison_requires_the_same_packet_format() -> None:
    """Equal decoded arrays cannot establish wire parity across entropy settings."""
    spikes = (np.arange(256).reshape(32, 8) % 7 == 0).astype(np.int8)
    first = SpikeCodec(entropy="varint", backend="python")
    verify_pair(first, SpikeCodec(entropy="varint"), spikes)
    with pytest.raises(ValueError, match="packet bytes differ"):
        verify_pair(first, SpikeCodec(entropy="huffman"), spikes)

    other, _ = SpikeCodec(entropy="huffman").compress(spikes)
    with pytest.raises(ValueError, match="timed packet differs"):
        benchmark_codec(first, spikes, "isi", reference=other)


def test_paired_comparison_requires_both_backends(capsys: pytest.CaptureFixture[str]) -> None:
    """Report one matching pair per family or refuse an incomplete installation."""
    spikes = (np.arange(43 * 16).reshape(43, 16) % 17 == 0).astype(np.int8)
    scenario = Scenario("Grouped probe", 30000, 5, correlated=True)
    if not all("rust" in probe_codec(name).backend_choices for name in list_codecs()):
        with pytest.raises(ValueError, match="rust"):
            compare(scenario, spikes, "both")
        assert not capsys.readouterr().out
        return

    compare(scenario, spikes, "both")
    report = capsys.readouterr().out
    for name in list_codecs():
        rows = re.findall(rf"^{name} +(python|rust) +.*? +([0-9,]+)$", report, re.M)
        assert [backend for backend, _ in rows] == ["python", "rust"]
        assert rows[0][1] == rows[1][1]
