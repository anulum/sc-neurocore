# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike codecs in an installation without the engine

"""Write packets where the engine is not installed and compare them with the packets written here.

An interpreter without the engine encodes one raster with every codec and reads its own packets
back. This process, which has the engine, encodes the same raster, so the two implementations are
held to the same bytes.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from sc_neurocore.spike_codec import (
    AERSpikeCodec,
    DeltaSpikeCodec,
    PredictiveSpikeCodec,
    SpikeCodec,
    StreamingSpikeCodec,
)
from tests.engine_requirement import require_engine
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter

ROWS, CHANNELS = 96, 12

ENCODE = """
import json, sys
from importlib.util import find_spec
import numpy as np
from sc_neurocore import spike_codec
raster = np.array(json.loads(sys.argv[1]), dtype=np.int8)
packets, same, refusals = {}, {}, {}
for name in ("AERSpikeCodec", "DeltaSpikeCodec", "SpikeCodec", "StreamingSpikeCodec"):
    codec = getattr(spike_codec, name)()
    packets[name] = codec.compress(raster)[0].hex()
    same[name] = bool((codec.decompress(bytes.fromhex(packets[name]), *raster.shape) == raster).all())
    try:
        getattr(spike_codec, name)(backend="rust")
    except ValueError as error:
        refusals[name] = str(error)
for predictor in ("ema", "lfsr", "context", "world_model"):
    codec = spike_codec.PredictiveSpikeCodec(predictor=predictor)
    packets[predictor] = codec.compress(raster)[0].hex()
    same[predictor] = bool(
        (codec.decompress(bytes.fromhex(packets[predictor]), *raster.shape) == raster).all()
    )
print(json.dumps({"engine": find_spec("sc_neurocore_engine") is not None, "packets": packets,
    "same": same, "refusals": refusals}))
"""


@pytest.fixture(scope="module")
def raster() -> np.ndarray:
    """Return spikes with a silent channel, a busy one and a burst."""
    spikes = (np.random.default_rng(7).random((ROWS, CHANNELS)) < 0.06).astype(np.int8)
    spikes[:, 3] = 0
    spikes[:, 5] = 1
    spikes[40:44] = 1
    return spikes


@pytest.fixture(scope="module")
def answer(raster: np.ndarray, tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    """Return what an interpreter without the engine makes of the raster.

    Parameters
    ----------
    raster : np.ndarray
        The spikes.
    tmp_path_factory : pytest.TempPathFactory
        Source of a folder for the interpreter.

    Returns
    -------
    dict[str, object]
        Packets, whether they were read back, and refusals, each by the name of the codec.
    """
    folder = tmp_path_factory.mktemp("codecs")
    python = reduced_interpreter(folder / "plain", withheld=["sc-neurocore-engine"])
    return run_in_reduced_interpreter(python, ENCODE, json.dumps(raster.tolist()))


def test_every_codec_reads_its_own_packets_back(answer: dict[str, object]) -> None:
    """The eight encodings are lossless in Python alone.

    Parameters
    ----------
    answer : dict[str, object]
        Answer of the interpreter without the engine.
    """
    assert answer["engine"] is False
    names = ["AERSpikeCodec", "DeltaSpikeCodec", "SpikeCodec", "StreamingSpikeCodec"]
    assert answer["same"] == dict.fromkeys([*names, "ema", "lfsr", "context", "world_model"], True)


def test_the_engine_is_refused_by_name(answer: dict[str, object]) -> None:
    """A caller who asks for the engine learns what is missing.

    Parameters
    ----------
    answer : dict[str, object]
        Answer of the interpreter without the engine.
    """
    refusals = answer["refusals"]
    assert isinstance(refusals, dict) and len(refusals) == 4
    for text in refusals.values():
        assert text.startswith("backend 'rust' needs sc_neurocore_engine with ")


def test_the_packets_are_those_of_the_engine(answer: dict[str, object], raster: np.ndarray) -> None:
    """An installation with the engine writes the same bytes.

    Parameters
    ----------
    answer : dict[str, object]
        Answer of the interpreter without the engine.
    raster : np.ndarray
        The spikes.
    """
    require_engine()
    here: dict[str, Any] = {
        "AERSpikeCodec": AERSpikeCodec(backend="rust"),
        "DeltaSpikeCodec": DeltaSpikeCodec(backend="rust"),
        "SpikeCodec": SpikeCodec(backend="rust"),
        "StreamingSpikeCodec": StreamingSpikeCodec(backend="rust"),
        "ema": PredictiveSpikeCodec(predictor="ema"),
        "lfsr": PredictiveSpikeCodec(predictor="lfsr"),
        "context": PredictiveSpikeCodec(predictor="context"),
        "world_model": PredictiveSpikeCodec(predictor="world_model"),
    }
    assert {name: codec.compress(raster)[0].hex() for name, codec in here.items()} == answer[
        "packets"
    ]
