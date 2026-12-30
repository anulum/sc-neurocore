# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Recording guide command sequence

"""Run the recording examples in the order a reader encounters them."""

import json
from pathlib import Path
import shlex
import wave

import numpy as np
import pytest

from sc_neurocore.bci_studio.bci_studio import SpikeCodec
from sc_neurocore.cli import main
from tests.codec_guide_inputs import write_verified_events
from tests.test_docs_tutorials_in_order import run_page

GUIDE = Path(__file__).resolve().parents[1] / "docs/guides/spike_codec_cli.md"


@pytest.mark.parametrize(
    ("reorder", "reason"),
    [
        (False, "Expected one complete record per event"),
        (True, "The payload differs from the verified recording"),
    ],
)
def test_guide_refuses_changed_events(tmp_path: Path, reorder: bool, reason: str) -> None:
    """Reject both a short file and a swap of two simultaneous events before the preview.

    Parameters
    ----------
    tmp_path : Path
        Directory for the verified recording and its extracted events.
    reorder : bool
        Exchange the first two 16-byte records or truncate the last one.
    reason : str
        Diagnostic for the failed check.
    """
    write_verified_events(tmp_path)
    payload = tmp_path / "events.bin"
    data = payload.read_bytes()
    payload.write_bytes(data[16:32] + data[:16] + data[32:] if reorder else data[:-1])
    ended = run_page(GUIDE, tmp_path)
    assert ended.returncode == 1
    assert ended.stderr.rstrip().endswith(f"ValueError: {reason}")


def test_recording_guide_keeps_inputs_and_earlier_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Run the documented commands in one directory and verify each decoded signal."""
    section = GUIDE.read_text(encoding="utf-8").split("## Encode, verify and decode\n", 1)[1]
    commands = section.split("\n## ", 1)[0].splitlines()
    monkeypatch.chdir(tmp_path)
    raster = (np.arange(64).reshape(8, 8) % 5 == 0).astype(np.int8)
    np.save("raster.npy", raster, allow_pickle=False)
    Path("events.csv").write_text("sample,channel\n0,1\n133,0\n9876,30\n", encoding="ascii")
    mask = np.arange(1024) % 7 == 0
    Path("telemetry.bin").write_bytes(SpikeCodec().encode(mask))
    samples = (np.arange(1602).reshape(-1, 2) % 127 - 63).astype("<i2")
    with wave.open("signal.wav", "wb") as wav:
        wav.setparams((2, 2, 20000, 0, "NONE", "uncompressed"))
        wav.writeframes(samples.tobytes())
    originals = {path: path.read_bytes() for path in tmp_path.iterdir()}

    for line in commands:
        if line.startswith("sc-neurocore codec "):
            args = shlex.split(line)[1:]
            assert args[1] in {"encode", "inspect", "verify", "decode"}
            assert "--force" not in args
            assert all(Path(arg).name == arg for arg in args)
            assert main(args) == 0, line

    batch = section.split("## Verify several recordings in one process\n", 1)[1]
    command = next(
        line for line in batch.splitlines() if line.startswith("sc-neurocore codec verify-many ")
    )
    verify = shlex.split(command)[1:]
    assert all(Path(arg).name == arg for arg in verify)
    capsys.readouterr()
    assert main(verify) == 0
    reports = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [report["input"] for report in reports] == ["raster.sc-codec", "events.sc-codec"]
    assert all(report["verified"] for report in reports)

    for path, original in originals.items():
        assert path.read_bytes() == original
    np.testing.assert_array_equal(np.load("restored.npy"), raster)
    np.testing.assert_array_equal(np.load("check.npy"), raster)
    events = np.load("events-raster.npy")
    assert events.shape == (10000, 32)
    np.testing.assert_array_equal(np.argwhere(events), [[0, 1], [133, 0], [9876, 30]])
    np.testing.assert_array_equal(np.load("telemetry-restored.npy"), mask[None, :])
    np.testing.assert_array_equal(np.load("samples.npy"), samples)
    with np.load("detections.npz") as detections:
        assert set(detections.files) == {"events", "offsets", "power"}
        assert detections["power"].size > 0
        np.testing.assert_array_equal(np.load("power.npy"), detections["power"])
