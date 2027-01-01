# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Cross-language TinySC packed data tests

"""Send identical edge inputs through Python and a linked TinySC host caller."""

from __future__ import annotations

import random
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from sc_neurocore.edge import (
    IzhikevichNeuron,
    Lfsr16,
    SCLayer,
    SCNetwork,
    and_packed,
    deserialize_weights,
    mux_packed,
    popcount_slice,
    serialize_weights,
)


@pytest.fixture(scope="module")
def tinysc(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the dependency-free Rust library and its host caller once."""
    target = tmp_path_factory.mktemp("tinysc")
    root = Path(__file__).resolve().parents[2]
    manifest = root / "crates/tinysc_riscv/Cargo.toml"
    binary = target / ("parity.exe" if sys.platform == "win32" else "parity")
    subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "--offline",
            "--manifest-path",
            str(manifest),
            "--target-dir",
            str(target),
        ],
        check=True,
    )
    library = target / "debug/libtinysc_riscv.rlib"
    subprocess.run(
        [
            "rustc",
            "--edition=2021",
            "-Dwarnings",
            str(Path(__file__).with_name("tinysc_parity.rs")),
            "--extern",
            f"tinysc_riscv={library}",
            "-o",
            str(binary),
        ],
        check=True,
    )
    return binary


@pytest.mark.parametrize(
    "seed,length", [(0, 0), (1, 1), (65535, 31), (3, 32), (0, 33), (0xACE1, 129), (17, 65535)]
)
def test_shared_stream_and_packed_operators(tinysc: Path, seed: int, length: int) -> None:
    """Check consecutive streams, packed operators, counts and the next register."""
    encoder = Lfsr16(seed)
    a, b, sel = (encoder.encode(threshold, length) for threshold in (32768, 15739, 46843))
    expected = bytearray()
    for stream in (a, b, sel, and_packed(a, b), mux_packed(a, b, sel)):
        expected.extend(struct.pack(f"<{len(stream) + 1}I", *stream, popcount_slice(stream)))
    expected.extend(struct.pack("<H", encoder.step()))
    actual = subprocess.check_output([str(tinysc), str(seed), str(length)])
    assert actual == expected


_INT32 = (-(1 << 31), (1 << 31) - 1)


def _izhikevich_in_rust(
    tinysc: Path, neuron: IzhikevichNeuron, currents: list[int]
) -> list[tuple[int, int, int]]:
    """Return spike, v and u of the Rust neuron after each current."""
    fields = (neuron.v_q16, neuron.u_q16, neuron.a_q16, neuron.b_q16, neuron.c_q16, neuron.d_q16)
    words = [*fields, 30 << 16, *currents]
    answer = subprocess.check_output(
        [str(tinysc), "izhikevich"], input=struct.pack(f"<{len(words)}i", *words)
    )
    return list(struct.iter_unpack("<3i", answer))


@pytest.mark.parametrize(
    "preset", ["regular_spiking", "fast_spiking", "chattering", "intrinsic_burst"]
)
def test_izhikevich_neuron_takes_the_same_steps(tinysc: Path, preset: str) -> None:
    """Every spike and every state of a preset agrees with the crate over 100 ms."""
    neuron: IzhikevichNeuron = getattr(IzhikevichNeuron, preset)()
    draw = random.Random(7)
    currents = [round(draw.uniform(-5.0, 25.0) * 65536) for _ in range(256 * 100)]
    expected = _izhikevich_in_rust(tinysc, neuron, currents)
    assert [(neuron.tick(i), neuron.v_q16, neuron.u_q16) for i in currents] == expected
    assert neuron.spike_count > 0


def test_izhikevich_neuron_stops_at_the_same_limits(tinysc: Path) -> None:
    """Fields and currents from the whole range of 32 bits give the same numbers."""
    draw = random.Random(11)
    limits = 0
    for _ in range(40):
        fields = [draw.choice((*_INT32, draw.randint(*_INT32))) for _ in range(6)]
        neuron = IzhikevichNeuron(*fields)
        currents = [draw.choice((*_INT32, draw.randint(*_INT32))) for _ in range(50)]
        expected = _izhikevich_in_rust(tinysc, neuron, currents)
        assert [(neuron.tick(i), neuron.v_q16, neuron.u_q16) for i in currents] == expected
        limits += sum(u in _INT32 for _, _, u in expected)
    assert limits > 0


def test_exported_network_through_rust(tinysc: Path) -> None:
    """Rebuild the entire blob from the Rust layer views and read it back in Python."""
    net = SCNetwork()
    net.add_layer(SCLayer(33, 2, threshold=65537, weights=[[0x80000001, 1], [0xFFFFFFFF, 0]]))
    net.add_layer(SCLayer(2, 1, threshold=7, weights=[[3]]))
    blob = serialize_weights(net.export_weights())
    returned = subprocess.check_output([str(tinysc)], input=blob)
    assert returned == blob
    assert (
        SCNetwork.from_weights(deserialize_weights(returned)).export_weights()
        == net.export_weights()
    )
