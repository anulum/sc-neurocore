# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — BCI and spike codec documentation examples

"""Exercise the BCI guide and spike codec API reference on the installed backends."""

from pathlib import Path
import re
import runpy
import wave

import numpy as np
import pytest

from sc_neurocore.spike_codec import LosslessStreamDecoder, probe_codec
from sc_neurocore.spike_codec.waveform_stream import detect_adc_bits
from tests.codec_guide_inputs import write_electrode_recording

DOCS = Path(__file__).resolve().parents[1] / "docs"


def _examples(page: str) -> list[str]:
    """Return the Python examples on one documentation page in reading order."""
    text = (DOCS / page).read_text(encoding="utf-8")
    return re.findall(r"^```python\n(.*?)^```$", text, re.M | re.S)


def test_bci_recording_examples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Encode a quiet start, a wider signal, a PCM recording and a short raster frame.

    Parameters
    ----------
    tmp_path : Path
        Directory for the electrode recording and the examples in reading order.
    monkeypatch : pytest.MonkeyPatch
        Run the examples beside their input files and restore the working directory.
    """
    monkeypatch.chdir(tmp_path)
    write_electrode_recording(tmp_path)
    script = tmp_path / "recording.py"
    script.write_text("\n".join(_examples("guides/bci_codec.md")), encoding="utf-8")
    session = runpy.run_path(str(script))

    windows = session["windows"]
    assert detect_adc_bits(windows[0]) < detect_adc_bits(np.concatenate(windows))
    available = probe_codec("lossless_stream")
    cpu = "rust" if "rust" in available.backend_choices else "python"
    assert session["stream_decoder"].backend == cpu
    expected = "gpu" if "gpu" in available.encoder_only_backends else cpu
    encoder = session["stream_encoder"]
    assert encoder.backend == expected
    encoder.reset()
    decoder = LosslessStreamDecoder(64, adc_bits=16, groups=64 if expected == "gpu" else 1)
    tail_window = session["gpu_windows"][-1]
    np.testing.assert_array_equal(
        decoder.decode(encoder.encode(tail_window), len(tail_window)), tail_window, strict=True
    )
    np.testing.assert_array_equal(session["decoded"].waveform, session["raw_int16"])
    assert session["suggested"] == "predictive"
    assert session["recommended"].predictor == "ema"
    assert session["custom"].predictor == "context"
    assert session["custom_packet"] != session["recommended_packet"]
    np.testing.assert_array_equal(session["recommended_raster"], session["spikes"], strict=True)

    source = tmp_path / "recording.wav"
    packets = list(session["read_spike_windows"](source))
    assert not any(chunk.events.any() for chunk in packets[:10])
    assert sum(len(chunk.power) for chunk in packets) == 6
    assert packets[-2].power[0, 1] > 0
    assert packets[-2].first_bin == 110
    assert packets[-2].events[0, 1] and packets[-2].offsets[0, 1] == 7
    tail = packets[-1]
    assert (tail.first_bin, tail.first_period) == (120, 6)
    assert tail.power.shape == (0, 2)
    np.testing.assert_array_equal(tail.events, [[1, 0]])
    np.testing.assert_array_equal(tail.offsets, [[5, -1]])

    # At 30 kHz a 30-sample bin can span two 200-row packets.
    fast = np.zeros(3223, dtype="<i2")
    fast[3199] = -16000
    with wave.open("fast.wav", "wb") as recording:
        recording.setparams((1, 2, 30000, 0, "NONE", ""))
        recording.writeframes(fast.tobytes())
    windows = list(session["read_spike_windows"](tmp_path / "fast.wav"))
    assert not any(chunk.events.any() for chunk in windows[:-1])
    final = windows[-1]
    assert final.first_bin == 106
    np.testing.assert_array_equal(final.events, [[1]])
    np.testing.assert_array_equal(final.offsets, [[19]])

    np.save("untimed.npy", fast)
    with pytest.raises(ValueError, match="sample rate is required"):
        next(session["read_spike_windows"](tmp_path / "untimed.npy"))

    source.write_bytes(source.read_bytes()[:-4])
    with pytest.raises(ValueError, match="truncated PCM16 recording"):
        next(session["read_spike_windows"](source))

    np.testing.assert_array_equal(session["recovered"], session["spikes"][-3:])


def test_spike_codec_reference(tmp_path: Path) -> None:
    """Check discovery and the complete stream including the final short packet."""
    script = tmp_path / "reference.py"
    script.write_text("\n".join(_examples("api/spike_codec.md")), encoding="utf-8")
    session = runpy.run_path(str(script))
    advertised = {
        "aer",
        "delta",
        "isi",
        "lossless_stream",
        "predictive",
        "spike_events",
        "streaming",
        "waveform",
    }
    assert advertised <= {entry.name for entry in session["catalogue"]}
    np.testing.assert_array_equal(np.concatenate(session["restored"]), session["x"])
