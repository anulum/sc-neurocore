# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Simulation capture, codec publication and verification

"""Exercise simulation spike recordings through the public network and decoder."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import pytest

from sc_neurocore.cli.codec.file import CodecFileHeader
from sc_neurocore.cli.codec.recording import decode_recording, encode_recording_windows
from sc_neurocore.network import Network, Population, SpikeMonitor, TimedArray
from sc_neurocore.network.spike_recording import export_spike_recording
from sc_neurocore.network.spike_recording_descriptor import verify_simulation_recording
from sc_neurocore.neurons.equation_builder import EquationNeuron
from tests.engine_requirement import require_engine


def _build(dt: float, values: list[float], *, seed: int = 184) -> tuple[Network, SpikeMonitor]:
    population = Population(
        EquationNeuron,
        4,
        params={
            "equations": {"v": "v + I"},
            "dt": 1.0,
            "method": "map",
            "state": {"v": 0.0},
            "threshold": "v >= 2.0",
            "reset": {"v": "0.0"},
        },
    )
    stimulus = TimedArray(values, dt=dt)
    stimulus.target = population
    monitor = SpikeMonitor(population)
    return Network(population, stimulus, monitor, seed=seed), monitor


@pytest.mark.parametrize(("encoder", "decoder"), [("python", "rust"), ("rust", "python")])
def test_recording_preserves_events_and_silence_across_backends(
    tmp_path: Path, encoder: str, decoder: str
) -> None:
    """Reopen a continued simulation through the opposite packet decoder."""
    require_engine()
    network, monitor = _build(0.001, [1.0] * 8 + [0.0] * 9)
    network.run(0.006, dt=0.001, backend="python")
    network.run(0.011, dt=0.001, backend="python")
    descriptor = tmp_path / "simulation.json"
    recording = export_spike_recording(network, monitor, descriptor, backend=encoder, frame_rows=5)
    assert recording == verify_simulation_recording(descriptor)
    assert (recording.start_step, recording.stop_step, recording.network_seed) == (0, 17, 184)
    assert recording.mpi_rank is None
    output = tmp_path / "decoded.npy"
    result = decode_recording(recording.codec_path, output, backend=decoder, field_name="raster")
    assert result.backend == decoder
    assert result.header.sample_rate_hz == 1000
    expected = np.zeros((17, 4), dtype=np.int8)
    expected[[1, 3, 5, 7], :] = 1
    np.testing.assert_array_equal(np.load(output, allow_pickle=False), expected)


@pytest.mark.parametrize("silent_last", [True, False])
@pytest.mark.parametrize("backend", ["python", "rust"])
def test_retargeted_monitor_keeps_one_population(
    tmp_path: Path, silent_last: bool, backend: str
) -> None:
    """Separate equal-sized, identically labelled sources even across silent runs."""
    require_engine()
    network, monitor = _build(0.001, [1.0] * 12)
    driven = monitor.population
    _, other = _build(0.001, [0.0] * 12)
    quiet = other.population
    network.add(quiet)
    assert driven.label == quiet.label
    monitor.population = driven if silent_last else quiet
    network.run(0.004, dt=0.001, backend="python")
    monitor.population = quiet if silent_last else driven
    path = tmp_path / "window.json"
    with pytest.raises(ValueError, match="authoritative capture"):
        export_spike_recording(network, monitor, path, allow_partial=True, backend=backend)
    assert not path.exists()
    for _ in range(2):
        network.run(0.004, dt=0.001, backend="python")
    with pytest.raises(ValueError, match="did not capture the full run"):
        export_spike_recording(network, monitor, path, backend=backend)
    assert not path.exists()
    result = export_spike_recording(
        network, monitor, path, allow_partial=True, backend=backend, frame_rows=3
    )
    assert verify_simulation_recording(path) == result
    assert (result.start_step, result.stop_step) == (4, 12)
    output = tmp_path / "window.npy"
    decoder = "rust" if backend == "python" else "python"
    decode_recording(result.codec_path, output, backend=decoder, field_name="raster")
    expected = np.zeros((8, 4), dtype=np.int8)
    if not silent_last:
        expected[1::2] = 1
    np.testing.assert_array_equal(np.load(output, allow_pickle=False), expected)


@pytest.mark.parametrize("switch", [False, True])
def test_rust_simulation_source_across_backend_change(tmp_path: Path, switch: bool) -> None:
    """A backend change preserves a silent interval only for the same population."""
    require_engine()
    source = Population("SCLapicqueLIFNeuron", 4)
    other = Population("SCLapicqueLIFNeuron", 4)
    monitor = SpikeMonitor(source)
    network = Network(source, other, monitor, seed=184)
    network.run(0.004, dt=0.001, backend="rust")
    if switch:
        monitor.population = other
    network.run(0.007, dt=0.001, backend="python")
    path = tmp_path / "continued.json"
    if switch:
        with pytest.raises(ValueError, match="did not capture the full run"):
            export_spike_recording(network, monitor, path, backend="rust")
        assert not path.exists()
    result = export_spike_recording(
        network, monitor, path, allow_partial=switch, backend="rust", frame_rows=3
    )
    start = 4 if switch else 0
    assert (result.start_step, result.stop_step) == (start, 11)
    assert verify_simulation_recording(path) == result
    output = tmp_path / "continued.npy"
    decode_recording(result.codec_path, output, backend="python", field_name="raster")
    np.testing.assert_array_equal(np.load(output, allow_pickle=False), np.zeros((11 - start, 4)))


def test_change_back_during_run_does_not_hide_mixed_sources(tmp_path: Path) -> None:
    """Switch away and back between steps, then export only a later stable interval."""
    network, monitor = _build(0.001, [1.0] * 12)
    original = monitor.population
    _, quiet = _build(0.001, [0.0] * 12)
    network.add(quiet.population)

    class Switch:
        """Retarget after the first step and restore after the third."""

        step = 0

        def observe_step(self, spikes: Mapping[Population, NDArray[np.int8]]) -> None:
            """Change the source only during the first run."""
            self.step += 1
            if self.step == 1:
                monitor.population = quiet.population
            elif self.step == 3:
                monitor.population = original

    network.add(Switch())
    network.run(0.004, dt=0.001, backend="python")
    path = tmp_path / "mixed.json"
    with pytest.raises(ValueError, match="authoritative capture"):
        export_spike_recording(network, monitor, path, allow_partial=True)
    assert not path.exists()
    network.run(0.004, dt=0.001, backend="python")
    monitor.population = original
    network.run(0.004, dt=0.001, backend="python")
    saved = export_spike_recording(network, monitor, path, allow_partial=True)
    assert (saved.start_step, saved.stop_step) == (4, 12)
    assert verify_simulation_recording(path) == saved
    output = tmp_path / "stable.npy"
    decode_recording(saved.codec_path, output, backend="python", field_name="raster")
    expected = np.zeros((8, 4), dtype=np.int8)
    expected[1::2] = 1
    np.testing.assert_array_equal(np.load(output, allow_pickle=False), expected)


def test_late_attachment_has_explicit_window_and_exact_fractional_clock(tmp_path: Path) -> None:
    """Retain the partial step offset and avoid rounding a nonintegral sample rate."""
    dt = 0.003
    network, early = _build(dt, [1.0] * 8 + [0.0] * 9)
    network.run(0.018, dt=dt, backend="python")
    late = SpikeMonitor(early.population)
    network.add(late)
    network.run(0.033, dt=dt, backend="python")
    descriptor = tmp_path / "late.json"
    with pytest.raises(ValueError, match="did not capture the full run"):
        export_spike_recording(network, late, descriptor)
    assert not descriptor.exists()
    result = export_spike_recording(network, late, descriptor, allow_partial=True, backend="python")
    assert verify_simulation_recording(descriptor) == result
    assert (result.start_step, result.stop_step, result.step_seconds) == (6, 17, dt)
    output = tmp_path / "late.npy"
    decoded = decode_recording(result.codec_path, output, backend="python", field_name="raster")
    assert decoded.header.sample_rate_hz is None
    expected = np.zeros((11, 4), dtype=np.int8)
    expected[1, :] = 1
    np.testing.assert_array_equal(np.load(output, allow_pickle=False), expected)


def test_silent_capture_and_descriptor_replacement_keep_complete_recordings(tmp_path: Path) -> None:
    """Publish a zero-event recording and retain old bytes across descriptor replacement."""
    silent, monitor = _build(0.001, [0.0] * 9)
    silent.run(0.009, dt=0.001, backend="python")
    descriptor = tmp_path / "simulation.json"
    original = export_spike_recording(silent, monitor, descriptor, backend="python")
    copy = tmp_path / "original.json"
    copy.write_bytes(descriptor.read_bytes())
    active, driven = _build(0.001, [1.0] * 9, seed=13)
    active.run(0.009, dt=0.001, backend="python")
    with pytest.raises(FileExistsError):
        export_spike_recording(active, driven, descriptor, backend="python")
    assert verify_simulation_recording(descriptor) == original
    replacement = export_spike_recording(
        active, driven, descriptor, backend="python", overwrite=True
    )
    assert replacement.codec_path != original.codec_path
    assert verify_simulation_recording(copy) == original
    assert verify_simulation_recording(descriptor) == replacement
    assert replacement.network_seed == 13
    output = tmp_path / "silent.npy"
    decode_recording(original.codec_path, output, backend="python", field_name="raster")
    np.testing.assert_array_equal(
        np.load(output, allow_pickle=False), np.zeros((9, 4), dtype=np.int8)
    )


@pytest.mark.parametrize(
    ("field", "value", "detail"),
    [
        ("start_step", True, "start step"),
        ("stop_step", 5, "geometry or clock"),
        ("step_seconds_hex", "0x1p-8", "canonical hex"),
        ("step_seconds_hex", 0.001, "step duration"),
        ("step_seconds_hex", "invalid-clock", "step duration"),
        ("step_seconds_hex", "inf", "finite and positive"),
        ("codec_size_bytes", 1, "size mismatch"),
        ("codec_sha256", "../recording", "codec digest"),
        ("mpi_rank", 1, "aggregate MPI rank"),
        ("network_seed", -1, "network seed"),
        ("schema_version", "another-schema", "unrecognised"),
    ],
)
def test_pair_verifier_rejects_inconsistent_descriptor(
    tmp_path: Path, field: str, value: object, detail: str
) -> None:
    """Refuse metadata changes before handing the encoded file to a decoder."""
    network, monitor = _build(0.001, [1.0] * 9)
    network.run(0.009, dt=0.001, backend="python")
    descriptor = tmp_path / "simulation.json"
    export_spike_recording(network, monitor, descriptor, backend="python")
    original = json.loads(descriptor.read_text(encoding="utf-8"))
    descriptor.write_text(json.dumps({**original, field: value}), encoding="utf-8")
    with pytest.raises(ValueError, match=detail):
        verify_simulation_recording(descriptor)


def test_pair_verifier_rejects_mutated_codec_file(tmp_path: Path) -> None:
    """Reject changed encoded bytes even if byte length was preserved."""
    network, monitor = _build(0.001, [1.0] * 9)
    network.run(0.009, dt=0.001, backend="python")
    descriptor = tmp_path / "simulation.json"
    recording = export_spike_recording(network, monitor, descriptor, backend="python")
    encoded = recording.codec_path.read_bytes()
    recording.codec_path.write_bytes(encoded[:-1] + bytes([encoded[-1] ^ 1]))
    with pytest.raises(ValueError, match="codec digest mismatch"):
        verify_simulation_recording(descriptor)


def test_export_refuses_unobserved_or_lossy_capture(tmp_path: Path) -> None:
    """Keep missing observation and lossy codec refusal distinct from valid silence."""
    network, monitor = _build(0.001, [0.0] * 9)
    descriptor = tmp_path / "simulation.json"
    with pytest.raises(ValueError, match="no authoritative capture"):
        export_spike_recording(network, monitor, descriptor)
    network.run(0.009, dt=0.001, backend="python")
    with pytest.raises(ValueError, match="requires a lossless raster codec"):
        export_spike_recording(network, monitor, descriptor, codec="isi", variant="lossy")
    assert not descriptor.exists()


def test_changed_seed_only_exports_latest_capture_when_allowed(tmp_path: Path) -> None:
    """An absolute capture describes one simulation seed, even for continued runs."""
    network, monitor = _build(0.001, [1.0] * 8)
    network.run(0.004, dt=0.001, backend="python")
    network.seed = 73
    network.run(0.004, dt=0.001, backend="python")
    descriptor = tmp_path / "reseeded.json"
    with pytest.raises(ValueError, match="did not capture the full run"):
        export_spike_recording(network, monitor, descriptor)
    result = export_spike_recording(network, monitor, descriptor, allow_partial=True)
    assert (result.start_step, result.stop_step, result.network_seed) == (4, 8, 73)
    assert verify_simulation_recording(descriptor) == result


def test_binary_export_refuses_duplicate_monitor_events(tmp_path: Path) -> None:
    """Repeated monitor registration cannot collapse two occurrences into one silently."""
    network, monitor = _build(0.001, [1.0] * 8)
    network.add(monitor)
    network.run(0.008, dt=0.001, backend="python")
    descriptor = tmp_path / "duplicate.json"
    with pytest.raises(ValueError, match="duplicate monitor events"):
        export_spike_recording(network, monitor, descriptor)
    assert not descriptor.exists()
    assert list(tmp_path.iterdir()) == []


def test_existing_wrong_content_cannot_replace_a_valid_descriptor(tmp_path: Path) -> None:
    """Abort on a conflicting immutable name and preserve the previous recording."""
    original, quiet = _build(0.001, [0.0] * 8)
    original.run(0.008, dt=0.001, backend="python")
    descriptor = tmp_path / "recording.json"
    first = export_spike_recording(original, quiet, descriptor, backend="python")

    alternate = tmp_path / "other"
    alternate.mkdir()
    revised, driven = _build(0.001, [1.0] * 8)
    revised.run(0.008, dt=0.001, backend="python")
    later = export_spike_recording(revised, driven, alternate / descriptor.name, backend="python")
    assert later.codec_path.name != first.codec_path.name
    (tmp_path / later.codec_path.name).write_bytes(b"incorrect immutable bytes")
    with pytest.raises(ValueError, match="differs from the completed recording"):
        export_spike_recording(revised, driven, descriptor, backend="python", overwrite=True)
    assert verify_simulation_recording(descriptor) == first


def test_pair_verifier_refuses_oversized_metadata(tmp_path: Path) -> None:
    """Stop reading a file beyond the public descriptor limit."""
    descriptor = tmp_path / "oversized.json"
    descriptor.write_bytes(b" " * 4097)
    with pytest.raises(ValueError, match="descriptor exceeds its size limit"):
        verify_simulation_recording(descriptor)


def test_invalid_seed_keeps_completed_monitor_unpublished(tmp_path: Path) -> None:
    """Refuse to present a boolean as an exact simulation seed in file metadata."""
    network, monitor = _build(0.001, [1.0] * 8, seed=True)
    network.run(0.008, dt=0.001, backend="python")
    with pytest.raises(ValueError, match="requires a non-negative integer"):
        export_spike_recording(network, monitor, tmp_path / "capture.json")
    assert list(tmp_path.iterdir()) == []


def test_large_exact_seed_cannot_publish_an_oversized_descriptor(tmp_path: Path) -> None:
    """Validate the complete descriptor before linking its recording file."""
    network, monitor = _build(0.001, [1.0] * 8, seed=10**4000)
    network.run(0.008, dt=0.001, backend="python")
    with pytest.raises(ValueError, match="descriptor exceeds its size limit"):
        export_spike_recording(network, monitor, tmp_path / "capture.json")
    assert list(tmp_path.iterdir()) == []


def test_export_refuses_event_outside_observed_window(tmp_path: Path) -> None:
    """Reject a monitor extension that reports an event beyond the simulation clock."""

    class OffsetSpikeMonitor(SpikeMonitor):
        """Expose a monitor extension with an invalid one-step timing offset."""

        def record(self, spikes: NDArray[np.int8], t_step: int) -> None:
            """Record the event on the next step rather than the supplied step."""
            super().record(spikes, t_step + 1)

    network, monitor = _build(0.001, [1.0] * 8)
    shifted = OffsetSpikeMonitor(monitor.population)
    network.add(shifted)
    network.run(0.008, dt=0.001, backend="python")
    with pytest.raises(ValueError, match="lies outside its captured interval"):
        export_spike_recording(network, shifted, tmp_path / "capture.json")
    assert list(tmp_path.iterdir()) == []


def test_descriptor_preserves_subhertz_capture_clock(tmp_path: Path) -> None:
    """Represent a positive fractional sample rate outside the codec header."""
    network, monitor = _build(2.0, [1.0] * 5)
    network.run(10.0, dt=2.0, backend="python")
    descriptor = tmp_path / "capture.json"
    result = export_spike_recording(network, monitor, descriptor, backend="python")
    assert result.step_seconds == 2.0 and verify_simulation_recording(descriptor) == result
    assert decode_recording(result.codec_path, backend="python").header.sample_rate_hz is None


def test_monitor_for_an_unregistered_population_does_not_claim_a_capture(tmp_path: Path) -> None:
    """Running the network cannot create observations of a population outside it."""
    network, _ = _build(0.001, [1.0] * 8)
    _, unattached = _build(0.001, [1.0] * 8)
    network.add(unattached)
    network.run(0.008, dt=0.001, backend="python")
    assert unattached.observed_steps == 0
    with pytest.raises(ValueError, match="no authoritative capture"):
        export_spike_recording(network, unattached, tmp_path / "capture.json")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("codec", "variant", "options"),
    [
        ("isi", "lossy", {}),
        ("predictive", "context", {"timing_precision": 2}),
    ],
)
def test_pair_verifier_refuses_valid_lossy_codec_bytes(
    tmp_path: Path, codec: str, variant: str, options: dict[str, str | int]
) -> None:
    """A consistent content digest cannot turn a lossy stream into a capture."""
    network, monitor = _build(0.001, [1.0] * 8)
    network.run(0.008, dt=0.001, backend="python")
    descriptor = tmp_path / "capture.json"
    export_spike_recording(network, monitor, descriptor, backend="python")
    header = CodecFileHeader(codec, variant, 8, 4, 8, 1000, options)
    staging = tmp_path / "other.sc-codec"
    encode_recording_windows(staging, header, [np.ones((8, 4), dtype=np.int8)], backend="python")
    payload = staging.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    staging.rename(tmp_path / f"{digest}.sc-codec")
    metadata = json.loads(descriptor.read_text(encoding="utf-8"))
    descriptor.write_text(
        json.dumps({**metadata, "codec_sha256": digest, "codec_size_bytes": len(payload)}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="requires a lossless raster codec"):
        verify_simulation_recording(descriptor)


@pytest.mark.parametrize(
    "extra",
    [
        '"start_step":17',
        '"step_seconds_hex":"0x1.0p-2"',
        '"codec_sha256":"' + "0" * 64 + '"',
        '"channels":4',
        r'"network\u005fseed":"7"',
    ],
)
def test_simulation_descriptor_rejects_repeated_fields(tmp_path: Path, extra: str) -> None:
    """Reject ambiguous captures even when the last field matches the original recording."""
    network, monitor = _build(0.001, [1.0] * 8 + [0.0] * 9)
    network.run(0.017, dt=0.001, backend="python")
    descriptor = tmp_path / "simulation.json"
    saved = export_spike_recording(network, monitor, descriptor, backend="python", frame_rows=5)
    original = descriptor.read_text(encoding="utf-8")
    descriptor.write_text("{" + extra + "," + original[1:], encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate field"):
        verify_simulation_recording(descriptor)
    descriptor.write_text(original, encoding="utf-8")
    assert verify_simulation_recording(descriptor) == saved


@pytest.mark.parametrize("view", ["empty", "short", "unpaired", "matrix", "fractional", "boolean"])
def test_export_refuses_incomplete_monitor_view(tmp_path: Path, view: str) -> None:
    """Do not replace a complete recording with a partial or non-indexable event view."""

    class DisplayMonitor(SpikeMonitor):
        """Present events in a reduced or rescaled form for display."""

        def raster_data(self) -> tuple[NDArray[np.generic], NDArray[np.generic]]:
            """Return the display view of the recorded simulation events."""
            steps, channels = super().raster_data()
            if view == "empty":
                return steps[:0], channels[:0]
            if view == "short":
                return steps[:-1], channels[:-1]
            if view == "unpaired":
                return steps, channels[:-1]
            if view == "matrix":
                return steps[:, None], channels[:, None]
            if view == "boolean":
                return steps, channels.astype(np.bool_)
            return steps * 0.001, channels

    network, monitor = _build(0.001, [1.0] * 8)
    display = DisplayMonitor(monitor.population)
    network.add(display)
    network.run(0.008, dt=0.001, backend="python")
    assert display.count == monitor.count == 16
    descriptor = tmp_path / "capture.json"
    saved = export_spike_recording(network, monitor, descriptor, backend="python")
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="monitor event arrays"):
        export_spike_recording(
            network, display, descriptor, backend="python", overwrite=True, allow_partial=True
        )
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before
    assert verify_simulation_recording(descriptor) == saved


def test_export_uses_only_the_completed_monitor_interval(tmp_path: Path) -> None:
    """A later event cannot extend the completed run or turn silence into a spike."""
    network, monitor = _build(0.001, [0.0] * 8)
    network.run(0.008, dt=0.001, backend="python")
    monitor.record_event(2, 8)
    descriptor = tmp_path / "quiet.json"
    saved = export_spike_recording(network, monitor, descriptor, backend="python")
    assert verify_simulation_recording(descriptor) == saved
    output = tmp_path / "quiet.npy"
    decode_recording(saved.codec_path, output, field_name="raster", backend="python")
    np.testing.assert_array_equal(
        np.load(output, allow_pickle=False), np.zeros((8, 4), dtype=np.int8)
    )
