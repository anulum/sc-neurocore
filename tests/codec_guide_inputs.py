# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Recordings for readers of the two codec guides

"""Produce the files that the Python examples read after the command-line steps."""

import json
from pathlib import Path
import wave

import numpy as np

from examples.spike_log_recording import convert, verify_report
from sc_neurocore.cli import main
from tests.test_spike_log_recording import delivery


def write_electrode_recording(folder: Path) -> None:
    """Write a stereo PCM16 recording with a crossing in the final short packet.

    Parameters
    ----------
    folder : Path
        Working directory of the BCI guide.
    """
    samples = np.zeros((2423, 2), dtype="<i2")
    samples[111, 0] = -12000  # Inside the default 2,000-sample warm-up.
    samples[2207, 1] = -16000
    samples[2405, 0] = -12000  # Inside the final 23-row packet.
    with wave.open(str(folder / "recording.wav"), "wb") as recording:
        recording.setparams((2, 2, 20000, 0, "NONE", ""))
        recording.writeframes(samples.tobytes())


def write_verified_events(folder: Path) -> None:
    """Convert and replay tied events across tick zero with one silent unit.

    Parameters
    ----------
    folder : Path
        Directory shared by the original delivery and the recording guide.
    """
    events = ((-3, 9), (-3, 2), (0, 2), (384, 9))
    clock = {
        "kind": "ordinal_convention",
        "native_tick_origin": "-3",
        "source_step_origin": "5",
        "ticks_per_source_step": "3",
    }
    plan = delivery(folder, events, plan_changes={"time_mapping": clock})
    recording = folder / "replay.sc-codec"
    report = folder / "replay.json"
    report.write_text(json.dumps(convert(folder, plan, recording)), encoding="utf-8")
    result = verify_report(folder, plan, recording, report, logical_payload=folder / "events.bin")
    (folder / "verified.json").write_text(json.dumps(result), encoding="utf-8")


def write_waveform_outputs(folder: Path) -> None:
    """Run the five waveform command pairs with a short second frame.

    Parameters
    ----------
    folder : Path
        Directory for the input array, recordings and decoded arrays.
    """
    samples = (np.arange(4137 * 2).reshape(-1, 2) % 127 - 63).astype(np.int16)
    samples[300, 0] = -12000
    samples[4100, 1] = 16000
    source = folder / "samples.npy"
    np.save(source, samples, allow_pickle=False)
    for variant in ("waveform", "full", "lossless", "lossless_rice", "spike"):
        recording = str(folder / f"{variant}.sc-codec")
        field = "spikes" if variant == "spike" else "waveform"
        output = folder / ("spikes.npy" if variant == "spike" else f"{variant}.npy")
        encode = ["codec", "encode", str(source), recording, "--codec", "waveform"]
        encode += ["--variant", variant, "--backend", "python", "--frame-rows", "4096"]
        decode = ["codec", "decode", recording, str(output), "--backend", "python"]
        assert main(encode) == 0
        assert main([*decode, "--field", field]) == 0
