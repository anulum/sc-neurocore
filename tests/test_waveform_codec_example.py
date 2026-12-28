# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Electrode waveform example on a sampled clock

"""Verify packet budgets, detector positions and distortion with the public waveform codec."""

from hashlib import sha256
import json
import math

from hypothesis import given
from hypothesis import strategies as st
import numpy as np
import pytest

from examples.demo_waveform_codec import check_packet, generate_realistic_waveform, main
from sc_neurocore.spike_codec import WaveformCodec, probe_codec


def test_short_record_exceeds_budget_independently_of_input_width(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The old ten-bit projection approved a packet larger than the entire budget."""
    main(["--channels", "1024", "--duration", "0.012549", "--backend", "python", "--json"])
    row = json.loads(capsys.readouterr().out)
    samples, pulses = generate_realistic_waveform(1024, 0.0125)
    packet, stats = WaveformCodec(backend="python", quantize_bits=4).compress(samples)
    assert row["frames"] == 250 and row["duration_s"] == 0.0125
    assert row["float32_bytes"] == samples.nbytes == 1_024_000
    assert row["input_sha256"] == sha256(samples.astype("<f4").tobytes()).hexdigest()
    assert row["packed_10bit_mbps"] == 204.8
    assert row["reference_16bit_bytes"] == 512_000
    assert row["reference_16bit_mbps"] == 327.68
    assert row["ratio_16bit"] == 512_000 / len(packet)
    assert row["packet_sha256"] == sha256(packet).hexdigest()
    assert row["packet_bytes"] == len(packet)
    assert row["event_bytes"] == stats.spike_bytes
    assert row["snippet_bytes"] == stats.snippet_bytes
    assert row["background_bytes"] == stats.background_bytes
    assert row["framing_bytes"] == 36
    assert stats.spike_bytes + stats.snippet_bytes + stats.background_bytes + 36 == len(packet)
    assert row["payload_mbps"] == len(packet) * 8 / 12_500
    assert row["packed_10bit_mbps"] / row["ratio_16bit"] < 15 < row["payload_mbps"]
    assert row["fits_budget"] is False
    assert row["injected_pulses"] == pulses == 1024
    assert 0 < row["verified_detections"] == stats.n_spikes_detected < pulses
    input_rms = np.sqrt(np.mean(np.square(samples.astype(np.float64))))
    assert row["input_rms_uv"] == pytest.approx(input_rms, rel=1e-12)
    decoded = WaveformCodec.decompress(packet, backend="python")
    assert decoded.waveform is not None
    error = decoded.waveform.astype(np.float64) - samples
    assert row["rmse_uv"] == pytest.approx(np.sqrt(np.mean(np.square(error))), rel=1e-12)
    assert row["peak_error_uv"] == np.max(np.abs(error))


def test_budget_boundary_uses_the_whole_unrounded_packet(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """One bit per second less than required fails, while exact equality passes."""
    samples, _ = generate_realistic_waveform(3, 0.02, 12500)
    packet, _ = WaveformCodec(backend="python", quantize_bits=6).compress(samples)
    bits_per_second = len(packet) * 8 * 50
    options = [
        "--channels",
        "3",
        "--duration",
        "0.02",
        "--fs",
        "12500",
        "--backend",
        "python",
        "--quantize",
        "6",
        "--json",
    ]
    for delta in (-1, 0, 1):
        budget = (bits_per_second + delta) / 1_000_000
        main([*options, "--budget-mbps", str(budget)])
        result = json.loads(capsys.readouterr().out)
        assert result["payload_mbps"] == bits_per_second / 1_000_000
        assert result["fits_budget"] is (delta >= 0)
        assert result["packet_sha256"] == sha256(packet).hexdigest()


def test_real_reader_selection_and_event_positions(capsys: pytest.CaptureFixture[str]) -> None:
    """Exchange packets where Rust is available and require an explicit error elsewhere."""
    options = ["--channels", "4", "--duration", "0.0201", "--threshold", "3.5", "--json"]
    main([*options, "--backend", "python"])
    reference = json.loads(capsys.readouterr().out)
    assert reference.pop("backend") == "python"
    assert reference.pop("native_scope") == "none"
    if "rust" not in probe_codec("waveform", "full").backend_choices:
        with pytest.raises(SystemExit) as exit_info:
            main([*options, "--backend", "rust"])
        assert exit_info.value.code == 2
        assert "rust" in capsys.readouterr().err
        return
    main([*options, "--backend", "rust"])
    native = json.loads(capsys.readouterr().out)
    assert native.pop("backend") == "rust"
    assert native.pop("native_scope") == "container"
    assert native == reference
    samples, _ = generate_realistic_waveform(4, 0.0201)
    for writer, reader in (("python", "rust"), ("rust", "python")):
        codec = WaveformCodec(backend=writer, quantize_bits=4, threshold_sigma=3.5)
        packet, _ = codec.compress(samples)
        assert sha256(packet).hexdigest() == reference["packet_sha256"]
        assert check_packet(samples, packet, backend=reader, threshold_sigma=3.5) == (
            reference["rmse_uv"],
            reference["peak_error_uv"],
            reference["verified_detections"],
        )


def test_falling_edges_and_refractory_boundary() -> None:
    """Keep an event 25 samples later and reject one exactly 24 samples later."""
    samples = np.zeros((128, 2), dtype=np.float32)
    samples[[1, 25, 26], 0] = [-10, -20, -30]
    samples[0, 1] = -5
    samples[[1, 64, 65], 1] = [-3, -50, -50]
    packet, _ = WaveformCodec(backend="python").compress(samples)
    rms, peak, count = check_packet(samples, packet, backend="python", threshold_sigma=4.5)
    decoded = WaveformCodec.decompress(packet, backend="python")
    assert decoded.waveform is not None and decoded.spike_raster is not None
    assert count == 3
    np.testing.assert_array_equal(np.argwhere(decoded.spike_raster), [[1, 0], [26, 0], [64, 1]])
    error = samples.astype(np.float64) - decoded.waveform
    assert rms == pytest.approx(np.linalg.norm(error) / math.sqrt(samples.size))
    assert peak == np.max(np.abs(error))
    for alternate in (samples[:, ::-1], np.roll(samples, 1, axis=0)):
        with pytest.raises(ValueError, match="detector"):
            check_packet(alternate, packet, backend="python", threshold_sigma=4.5)
    with pytest.raises(ValueError, match="dimensions"):
        check_packet(samples[:-1], packet, backend="python", threshold_sigma=4.5)


def test_incomplete_observations_do_not_count_as_silence() -> None:
    """Reject a missing sample or invalid threshold even in an otherwise silent recording."""
    samples = np.zeros((32, 1), dtype=np.float32)
    packet, _ = WaveformCodec(backend="python").compress(samples)
    for threshold in (0.0, math.nan):
        with pytest.raises(ValueError, match="threshold"):
            check_packet(samples, packet, backend="python", threshold_sigma=threshold)
    masked = np.ma.array(samples.copy(), mask=False)
    masked[0, 0] = np.ma.masked
    samples[-1, 0] = np.nan
    for incomplete in (masked, samples):
        with pytest.raises(ValueError, match="fully observed"):
            check_packet(incomplete, packet, backend="python", threshold_sigma=4.5)


@pytest.mark.parametrize("threshold", [1e39, 1e38, 5e-324])
def test_threshold_must_survive_float32_arithmetic(
    threshold: float, capsys: pytest.CaptureFixture[str]
) -> None:
    """A finite argument may overflow on conversion or scaling, or round to zero."""
    samples, _ = generate_realistic_waveform(3, 0.011)
    packet, _ = WaveformCodec(backend="python").compress(samples)
    with pytest.raises(ValueError, match="detection threshold.*float32"):
        check_packet(samples, packet, backend="python", threshold_sigma=threshold)
    for backend in ("python", "auto"):
        options = ["--backend", backend, "--channels", "3", "--duration", "0.011"]
        with pytest.raises(SystemExit) as exit_info:
            main([*options, "--threshold", str(threshold), "--json"])
        assert exit_info.value.code == 2
        report = capsys.readouterr()
        assert not report.out
        assert "detection threshold" in report.err and "float32" in report.err


@pytest.mark.parametrize("mode", ["spike", "waveform", "lossless", "lossless_rice"])
def test_other_modes_cannot_supply_full_mode_measurements(mode: str) -> None:
    """Even a perfect integer reconstruction lacks a detected event raster."""
    samples = np.zeros((37, 3), dtype=np.int16)
    packet, _ = WaveformCodec(mode=mode, backend="python").compress(samples)
    with pytest.raises(ValueError, match="full waveform"):
        check_packet(samples.astype(np.float32), packet, threshold_sigma=4.5, backend="python")


@given(rows=st.integers(1, 600), channels=st.integers(1, 5), fraction=st.integers(0, 9))
def test_grid_never_rounds_a_partial_sample_up(rows: int, channels: int, fraction: int) -> None:
    """Decimal milliseconds on the grid and between samples give the same silent input."""
    duration = (10 * rows + fraction) / 10_000
    samples, pulses = generate_realistic_waveform(channels, duration, 1000, 0.0, (0.0, 0.0))
    assert pulses == 0
    np.testing.assert_array_equal(
        samples, np.zeros((rows, channels), dtype=np.float32), strict=True
    )


def test_grid_edges_and_reproducible_pulses(capsys: pytest.CaptureFixture[str]) -> None:
    """Preserve decimal grid boundaries, even with a single possible pulse position."""
    main(["--channels", "1", "--duration", "0.29", "--fs", "100"])
    text = capsys.readouterr().out
    assert "29 frames" in text
    assert "Injected pulses 0, verified detections 0" in text
    assert "Lossy reconstruction" in text
    assert "Fits payload budget (excluding transport overhead)  True" in text
    samples, count = generate_realistic_waveform(3, 0.01005, noise_uv=0.0)
    assert samples.shape == (201, 3) and count == 3
    np.testing.assert_array_equal(np.count_nonzero(samples, axis=0), [10, 20, 20])
    repeated, _ = generate_realistic_waveform(3, 0.01005, noise_uv=0.0)
    np.testing.assert_array_equal(samples, repeated, strict=True)


@pytest.mark.parametrize(
    ("flag", "value", "problem"),
    [
        ("--channels", "0", "channels"),
        ("--duration", "0", "duration"),
        ("--duration", "nan", "duration"),
        ("--fs", "-1", "sample rate"),
        ("--fs", "inf", "sample rate"),
        ("--duration", "0.00004", "at least one sample"),
        ("--channels", "268435457", "sample limit"),
        ("--quantize", "9", "quantize_bits"),
        ("--threshold", "nan", "threshold_sigma"),
        ("--budget-mbps", "inf", "budget"),
        ("--budget-mbps", "0", "budget"),
    ],
)
def test_unusable_configuration_exits_before_reporting(
    flag: str, value: str, problem: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Refuse an invalid input instead of assigning it a link decision."""
    with pytest.raises(SystemExit) as exit_info:
        main([flag, value])
    assert exit_info.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert problem in captured.err


def test_reject_invalid_pulse_parameters() -> None:
    """Reject negative variation, undefined noise and inverted rate bounds."""
    with pytest.raises(ValueError, match="channels"):
        generate_realistic_waveform(True, 0.1)
    for noise in (-1.0, math.inf, 1e39, 5e-324):
        with pytest.raises(ValueError, match="noise"):
            generate_realistic_waveform(4, 0.1, noise_uv=noise)
    for rates in ((-1.0, 2.0), (2.0, 1.5), (1.0, math.nan)):
        with pytest.raises(ValueError, match="pulse rates"):
            generate_realistic_waveform(4, 0.1, firing_rate_range=rates)
