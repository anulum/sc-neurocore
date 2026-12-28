# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Lossless raster comparison regressions

"""Check the public benchmark paths with real packets and independent byte counts."""

from hashlib import sha256
from importlib.util import find_spec
import json
import lzma
from pathlib import Path
import zlib

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from numpy.typing import NDArray
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import array_shapes, arrays

from examples._codec_comparison import measure, report
from examples.codec_benchmark_realistic import (
    generate_realistic_raster,
    main as sorting_main,
    raster_from_trains,
)
from examples.codec_benchmark_suite import baseline, main as suite_main
from sc_neurocore.spike_codec import PredictiveSpikeCodec, SpikeCodec, probe_codec

PACKETS = Path(__file__).resolve().parents[1] / "benchmarks/results/spike_raster_examples.json"
CONFIGURATIONS = {
    "isi-varint",
    "isi-huffman",
    "isi-auto",
    "delta-g4",
    "delta-g8",
    "aer",
    "streaming-20",
    "predictive-ema",
    "predictive-lfsr",
    "predictive-ctx",
    "predictive-world",
}


@pytest.mark.parametrize("packed", [True, False])
def test_byte_compressors_count_cells_and_keep_padding_out_of_input_size(packed: bool) -> None:
    """The ninth cell occupies a new byte but adds only one bit to the numerator."""
    spikes = np.array([[1, 0, 1], [1, 0, 0], [1, 1, 1]], dtype=np.int8)
    raw = bytes([0xB3, 0x80]) if packed else bytes([1, 0, 1, 1, 0, 0, 1, 1, 1])
    for method, packet in (
        ("zlib", zlib.compress(raw, 9)),
        ("xz", lzma.compress(raw, format=lzma.FORMAT_XZ, preset=6)),
    ):
        result = baseline(spikes, method, packed=packed)
        assert result["lossless"] and result["backend"] == "stdlib"
        assert result["compressed_bytes"] == len(packet)
        assert result["ratio"] == 9 / (8 * len(packet))
        assert result["packet_sha256"] == sha256(packet).hexdigest()
        assert result["codec"].endswith("-packed" if packed else "-int8")
        assert result["prediction_accuracy"] is None


def test_baselines_reject_an_unknown_method_and_nonbinary_input() -> None:
    """Do not measure another method or collapse amplitudes into single bits."""
    samples = np.zeros((2, 4), dtype=np.int8)
    with pytest.raises(ValueError, match="zlib or xz"):
        baseline(samples, "gzip", packed=True)
    for invalid in (samples[0], samples[:0]):
        with pytest.raises(ValueError, match="int8 raster"):
            baseline(np.asarray(invalid), "xz", packed=False)
    masked = np.ma.array(samples, mask=False)
    masked[1, 2] = np.ma.masked
    samples[1, 2] = 2
    for packed in (False, True):
        with pytest.raises(ValueError, match="binary raster"):
            baseline(samples, "zlib", packed=packed)
        with pytest.raises(ValueError, match="fully observed"):
            baseline(masked, "xz", packed=packed)


def test_binary_values_in_a_wider_file_are_not_an_int8_baseline(tmp_path: Path) -> None:
    """Reject a wider type even if its values would fit into one bit each."""
    path = tmp_path / "wider.npy"
    np.save(path, np.eye(8, dtype=np.int16), allow_pickle=False)
    loaded = np.load(path, allow_pickle=False)
    for packed in (False, True):
        with pytest.raises(ValueError, match="int8 raster"):
            baseline(loaded, "zlib", packed=packed)


def test_comparison_records_every_configuration_and_checks_cross_decoding() -> None:
    """Use a nonaligned last window with simultaneous spikes and a silent column."""
    spikes = np.zeros((43, 9), dtype=np.int8)
    spikes[[0, 31, 42], :] = 1
    spikes[:, 2] = 0
    spikes[1::5, 7] = 1
    reference = spikes.copy()
    pure = measure(spikes, "python")
    assert len(pure) == len(CONFIGURATIONS)
    assert {row["codec"] for row in pure} == CONFIGURATIONS
    for row in pure:
        assert row["ratio"] == 387 / (8 * row["compressed_bytes"])
        assert row["backend"] == "python" and row["lossless"]
        assert (row["prediction_accuracy"] is not None) == row["codec"].startswith("predictive-")
    codec = PredictiveSpikeCodec(predictor="context", context_bits=8, backend="python")
    packet, info = codec.compress(spikes)
    context = next(row for row in pure if row["codec"] == "predictive-ctx")
    assert context["packet_sha256"] == sha256(packet).hexdigest()
    assert context["prediction_accuracy"] == info.prediction_accuracy
    if "rust" in probe_codec("predictive", "world_model").backend_choices:
        pairs = measure(spikes, "both")
        assert len(pairs) == 2 * len(CONFIGURATIONS)
        for expected in pure:
            rows = [r for r in pairs if r["codec"] == expected["codec"]]
            assert [r["backend"] for r in rows] == ["python", "rust"]
            for result in rows:
                assert result["packet_sha256"] == expected["packet_sha256"]
                assert result["compressed_bytes"] == expected["compressed_bytes"]
                assert result["ratio"] == expected["ratio"]
                assert result["prediction_accuracy"] == expected["prediction_accuracy"]
    else:
        with pytest.raises(ValueError, match="rust"):
            measure(spikes, "both")
    assert_array_equal(spikes, reference, strict=True)


def test_density_cli_verifies_every_seeded_input(capsys: pytest.CaptureFixture[str]) -> None:
    """Regenerate the published density inputs and compare complete ISI packets."""
    suite_main(["--workload", "density", "--backend", "python", "--json-lines"])
    lines = capsys.readouterr().out.splitlines()
    observed = json.loads(PACKETS.read_bytes())["rasters"][3:11]
    rng = np.random.RandomState(42)
    codec = SpikeCodec(entropy="auto", backend="python")
    rates = (0.001, 0.005, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3)
    for line, probability, reference in zip(lines, rates, observed, strict=True):
        record = json.loads(line)
        samples = (rng.random((2000, 64)) < probability).astype(np.int8)
        assert record["shape"] == [2000, 64] and record["input_bits"] == 128000
        assert record["int8_sha256"] == sha256(samples.tobytes()).hexdigest()
        assert record["int8_sha256"] == reference["int8_sha256"]
        assert record["spikes"] == int(samples.sum())
        rows = record["results"]
        assert len(rows) == 5
        assert {r["codec"] for r in rows} == {
            "isi-auto",
            "zlib-9-int8",
            "zlib-9-packed",
            "xz-6-int8",
            "xz-6-packed",
        }
        assert [r["compressed_bytes"] for r in rows] == sorted(r["compressed_bytes"] for r in rows)
        for row in rows:
            assert row["lossless"] and row["ratio"] == 16000 / row["compressed_bytes"]
        packet, info = codec.compress(samples)
        isi = next(r for r in rows if r["codec"] == "isi-auto")
        assert isi["ratio"] == info.compression_ratio
        assert isi["packet_sha256"] == sha256(packet).hexdigest()
        for saved in reference["results"]:
            if saved["codec"] == "isi-auto":
                assert saved["packet_sha256"] == isi["packet_sha256"]
                assert saved["compressed_bytes"] == len(packet)


def test_packet_record_has_matched_routes_and_complete_byte_counts() -> None:
    """Check the size comparison independently of machine-dependent call durations."""
    data = json.loads(PACKETS.read_bytes())
    rasters = data["rasters"]
    assert len(rasters) == len({s["int8_sha256"] for s in rasters}) == 15
    assert data["parameters"]["repeats"] >= 5
    paired = {(name, route) for name in CONFIGURATIONS for route in ("python", "rust")}
    pairs = streams = 0
    baseline = {
        ("zlib-9-packed", "stdlib"),
        ("zlib-9-int8", "stdlib"),
        ("xz-6-packed", "stdlib"),
        ("xz-6-int8", "stdlib"),
    }
    for index, sample in enumerate(rasters):
        steps, units = sample["shape"]
        assert sample["input_bits"] == steps * units
        assert 0 <= sample["spikes"] <= steps * units
        results = sample["results"]
        entries = {(row["codec"], row["backend"]): row for row in results}
        assert len(entries) == len(results)
        if 3 <= index < 11:
            assert entries.keys() == baseline | {("isi-auto", "python"), ("isi-auto", "rust")}
        else:
            assert entries.keys() == paired
        for (name, route), row in entries.items():
            assert row["lossless"] is True
            assert len(bytes.fromhex(row["packet_sha256"])) == 32
            assert row["ratio"] == (steps * units) / (8 * row["compressed_bytes"])
            assert "compress_ms" not in row and "decompress_ms" not in row
            if route == "stdlib":
                streams += 1
            elif route == "python":
                assert entries[name, "rust"] == {**row, "backend": "rust"}
                pairs += 1
    assert pairs == data["parameters"]["python_rust_pairs_per_run"] == 85
    assert streams == data["parameters"]["stdlib_streams_per_run"] == 32


def test_printed_throughput_uses_logical_bits_and_requires_valid_results(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A clock below its resolution or a lossy result cannot enter either report."""
    spikes = np.zeros((123, 17), dtype=np.int8)
    rows = measure(spikes, "python", isi_only=True)
    row = rows[0]
    report("Silent", spikes, rows, False)
    text = capsys.readouterr().out
    assert "One bit per cell" in text and "Enc (Mbit/s)" in text
    line = next(line for line in text.splitlines() if line.startswith("isi-auto"))
    assert line.split()[-2] == f"{2091 / (1000 * row['compress_ms']):.2f}"
    assert line.endswith("-")
    lossy = row.copy()
    lossy["lossless"] = False
    for json_lines in (True, False):
        with pytest.raises(ValueError, match="lossless"):
            report("Missing", spikes, [], json_lines)
        with pytest.raises(ValueError, match="lossless"):
            report("Lossy", spikes, [lossy], json_lines)
        for invalid in (0.0, -1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="clock"):
                report("Elapsed", spikes, [{**row, "compress_ms": invalid}], json_lines)
            with pytest.raises(ValueError, match="clock"):
                report("Elapsed", spikes, [{**row, "decompress_ms": invalid}], json_lines)
    assert not capsys.readouterr().out


def test_sorted_units_preserve_boundaries_silence_and_unit_order() -> None:
    """Keep simultaneous events on separate units and any silence at either end."""
    result = raster_from_trains(
        [np.array([0, 3]), np.empty(0, dtype=np.int64), np.array([3, 6])], 7
    )
    expected = np.zeros((7, 3), dtype=np.int8)
    expected[[0, 3], 0] = 1
    expected[[3, 6], 2] = 1
    assert_array_equal(result, expected, strict=True)
    silent = raster_from_trains([np.array([1])], 4)
    assert_array_equal(silent[:, 0], np.array([0, 1, 0, 0], dtype=np.int8), strict=True)


def test_masked_spike_times_are_neither_silent_nor_observed() -> None:
    """Never turn a hidden index into an event, even if it happens to be in range."""
    times = np.array([0, 2, 4], dtype=np.int64)
    train = np.ma.array(times, mask=False)
    raster = raster_from_trains([train], 5)
    assert_array_equal(raster[:, 0], np.array([1, 0, 1, 0, 1], np.int8), strict=True)
    train[1] = np.ma.masked
    with pytest.raises(ValueError, match="fully observed"):
        raster_from_trains([train], 5)
    train[:] = np.ma.masked
    with pytest.raises(ValueError, match="fully observed"):
        raster_from_trains([times, train], 5)


@given(
    arrays(
        dtype=np.int8,
        shape=array_shapes(min_dims=2, max_dims=2, max_side=33),
        elements=st.integers(0, 1),
    )
)
def test_unit_trains_round_trip_binary_grids_through_isi(grid: NDArray[np.int8]) -> None:
    """Each original cell must survive conversion from sample positions and packet decoding."""
    trains = [np.flatnonzero(column).astype(np.int64) for column in grid.T]
    raster = raster_from_trains(trains, grid.shape[0])
    assert_array_equal(raster, grid, strict=True)
    codec = SpikeCodec(entropy="auto", backend="python")
    packet, details = codec.compress(raster)
    assert details.compression_ratio == grid.size / (8 * len(packet))
    assert_array_equal(codec.decompress(packet, *grid.shape), grid, strict=True)


def test_invalid_sample_indices_never_wrap_clip_or_merge() -> None:
    """Reject values that would conceal a different event stream."""
    for bad in ([-1, 1], [0, 7], [1, 1], [6, 3], [[1]], [1.5], [np.timedelta64(1, "ms")]):
        with pytest.raises(ValueError, match="sample|interval|increasing"):
            raster_from_trains([np.asarray(bad)], 7)
    with pytest.raises(ValueError, match="frames and units"):
        raster_from_trains([], 4)
    with pytest.raises(ValueError, match="frames and units"):
        raster_from_trains([np.array([0])], 0)
    for units, seconds, hz in ((0, 1, 30000), (1, -1, -2), (1, 0, 1), (1, 0.5, 3)):
        with pytest.raises(ValueError, match="positive"):
            generate_realistic_raster(units, seconds, fs=hz)


def test_sorting_cli_requires_the_requested_source(capsys: pytest.CaptureFixture[str]) -> None:
    """An absent optional package must not turn a requested comparison into a success."""
    if find_spec("spikeinterface") is None:
        for run, args in (
            (sorting_main, []),
            (suite_main, ["--realistic", "--workload", "density"]),
        ):
            with pytest.raises(SystemExit) as failure:
                run(args)
            assert failure.value.code == 2
            captured = capsys.readouterr()
            assert "SpikeInterface is required" in captured.err
            assert not captured.out
    else:
        first = generate_realistic_raster(10, 2.0)
        second = generate_realistic_raster(10, 2.0)
        assert first.shape == (60000, 10) and first.dtype == np.int8
        assert int(first.sum()) > 0
        assert_array_equal(first, second, strict=True)
