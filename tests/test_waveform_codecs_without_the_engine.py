# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Waveform and event codecs in installations without the engine

"""Encode a recording without the engine and the optional packages, and with broken ones.

An interpreter without the engine, PyWavelets and Zstandard encodes one recording with every
waveform mode, the lossless stream and the event codec. This process, which has the engine,
encodes the same recording, so the two implementations are held to the same bytes. A package that
is installed but cannot be imported is reported and never treated as absent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sc_neurocore.spike_codec import SpikeEventEncoder
from sc_neurocore.spike_codec.waveform_codec import WaveformCodec
from sc_neurocore.spike_codec.waveform_stream import LosslessStreamEncoder
from tests.engine_requirement import require_engine
from tests.studio_linked_installation import linked_installation, run_in_installation
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter

ROWS, CHANNELS = 260, 3
#: Modes whose sections use neither the wavelets nor the Zstandard frames.
SAME_BYTES = ("spike", "lossless", "lossless_rice")

ENCODE = """
import json, sys
from importlib.util import find_spec
import numpy as np
from sc_neurocore.spike_codec import SpikeEventDecoder, SpikeEventEncoder
from sc_neurocore.spike_codec.waveform_codec import WaveformCodec
from sc_neurocore.spike_codec.waveform_stream import LosslessStreamDecoder, LosslessStreamEncoder
samples = np.array(json.loads(sys.argv[1]), dtype=np.int16)
rows, channels = samples.shape
packets, waveforms = {}, {}
for mode in ("spike", "waveform", "full", "lossless", "lossless_rice"):
    packet = WaveformCodec(mode=mode).compress(samples)[0]
    waveform = WaveformCodec.decompress(packet).waveform
    packets[mode] = packet.hex()
    waveforms[mode] = None if waveform is None else np.asarray(waveform).tolist()
stream, events = LosslessStreamEncoder(channels), SpikeEventEncoder(channels, 20000.0)
packets["stream"], packets["events"] = stream.encode(samples).hex(), events.encode(samples).hex()
reader, event_reader = LosslessStreamDecoder(channels), SpikeEventDecoder(channels, 20)
restored = reader.decode(bytes.fromhex(packets["stream"]), rows)
raster = event_reader.decode(bytes.fromhex(packets["events"]), rows).events
refusals = []
for build in (
    lambda: WaveformCodec(backend="rust"),
    lambda: LosslessStreamDecoder(channels, backend="rust"),
    lambda: SpikeEventDecoder(channels, 20, backend="rust"),
    lambda: LosslessStreamEncoder(1, backend="gpu", gpu_max_samples=4),
):
    try:
        refusals.append(type(build()).__name__)
    except ValueError as error:
        refusals.append(str(error))
print(json.dumps({
    "installed": [n for n in ("sc_neurocore_engine", "pywt", "zstandard") if find_spec(n)],
    "backends": [part.backend for part in (stream, reader, events, event_reader)],
    "device": stream.device,
    "packets": packets,
    "waveforms": waveforms,
    "stream_is_lossless": bool((restored == samples).all()),
    "event_rows": len(raster),
    "refusals": refusals,
}))
"""

BROKEN_ENGINE = """
import json
from sc_neurocore.spike_codec import SpikeEventEncoder
from sc_neurocore.spike_codec.waveform_codec import WaveformCodec
from sc_neurocore.spike_codec.waveform_stream import LosslessStreamEncoder
missing = []
for build in (WaveformCodec, lambda: LosslessStreamEncoder(1), lambda: SpikeEventEncoder(1, 20000.0)):
    try:
        missing.append(type(build()).__name__)
    except ModuleNotFoundError as error:
        missing.append(error.name)
print(json.dumps({"missing": missing}))
"""

BROKEN_ZSTANDARD = """
import json
import numpy as np
from sc_neurocore.spike_codec.waveform_codec import WaveformCodec
missing = {}
for backend in ("python", "rust"):
    try:
        codec = WaveformCodec(mode="full", backend=backend)
        missing[backend] = len(codec.compress(np.ones((64, 1), dtype=np.int16))[0])
    except ModuleNotFoundError as error:
        missing[backend] = error.name
print(json.dumps(missing))
"""


@pytest.fixture(scope="module")
def recording() -> np.ndarray[Any, Any]:
    """Return samples of a slow wave per channel with three large negative peaks."""
    rows = np.arange(ROWS)[:, None]
    samples = (rows % 29 - 17 + 40 * np.arange(CHANNELS)[None, :]).astype(np.int16)
    samples[[20, 130, 240]] = np.arange(CHANNELS) * 100 - 12000
    return samples


@pytest.fixture(scope="module")
def plain(
    recording: np.ndarray[Any, Any], tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Any]:
    """Return what an interpreter without the three packages makes of the recording."""
    python = reduced_interpreter(
        tmp_path_factory.mktemp("waveforms") / "plain",
        withheld=["sc-neurocore-engine", "PyWavelets", "zstandard"],
    )
    return run_in_reduced_interpreter(python, ENCODE, json.dumps(recording.tolist()))


def test_python_encodes_and_reads_alone(plain: dict[str, Any]) -> None:
    """Every codec chooses Python, restores a lossless recording and refuses the engine by name."""
    assert plain["installed"] == []
    assert plain["backends"] == ["python"] * 4
    assert plain["device"] is None
    assert plain["stream_is_lossless"] is True
    assert plain["event_rows"] == ROWS // 20
    assert [refusal.partition(" with ")[0] for refusal in plain["refusals"][:3]] == [
        "backend 'rust' needs sc_neurocore_engine"
    ] * 3
    assert "WaveformLosslessGpuEncoder" in plain["refusals"][3]


def test_the_packets_are_those_of_the_engine(
    plain: dict[str, Any], recording: np.ndarray[Any, Any]
) -> None:
    """An installation with the engine writes the same bytes where no optional package is used."""
    require_engine()
    here = {
        mode: WaveformCodec(mode=mode, backend="rust").compress(recording)[0] for mode in SAME_BYTES
    }
    here["stream"] = LosslessStreamEncoder(CHANNELS, backend="rust").encode(recording)
    here["events"] = SpikeEventEncoder(CHANNELS, 20000.0, backend="rust").encode(recording)
    assert {name: packet.hex() for name, packet in here.items()} == {
        name: plain["packets"][name] for name in here
    }


@pytest.mark.parametrize("mode", ["spike", "waveform", "full", "lossless", "lossless_rice"])
def test_every_packet_is_read_here_as_it_was_there(plain: dict[str, Any], mode: str) -> None:
    """An installation with the optional packages reads the sections written without them."""
    waveform = WaveformCodec.decompress(bytes.fromhex(plain["packets"][mode])).waveform
    expected = plain["waveforms"][mode]
    assert (None if waveform is None else np.asarray(waveform).tolist()) == expected


def test_an_engine_that_cannot_be_imported_is_not_taken_for_absent(tmp_path: Path) -> None:
    """An installed engine whose own import fails is reported with the name that is missing."""
    source = linked_installation(tmp_path, real_files=[])
    engine = source / "sc_neurocore_engine"
    engine.mkdir()
    (engine / "__init__.py").touch()
    (engine / "sc_neurocore_engine.py").write_text("import absent_part\n", encoding="utf-8")
    assert run_in_installation(source, BROKEN_ENGINE) == {"missing": ["absent_part"] * 3}


def test_a_zstandard_that_cannot_be_imported_is_reported_by_both(tmp_path: Path) -> None:
    """Neither implementation turns to another compression when the installed one is broken."""
    require_engine()
    source = linked_installation(tmp_path, real_files=[])
    (source / "zstandard.py").write_text("import absent_part\n", encoding="utf-8")
    assert run_in_installation(source, BROKEN_ZSTANDARD) == dict.fromkeys(
        ("python", "rust"), "absent_part"
    )
