# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — NumPy cross-check for the native Mojo bundle

"""Run explicitly in the accelerator build job with the pinned Mojo executable."""

import os
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from sc_neurocore.accel.mojo.isa_baseline import pin_isa
from sc_neurocore.synapses.bcm import BCMSynapse
from tools.host_limits import time_limit


def _row(lines: Iterator[str], tag: str) -> list[str]:
    """Require the complete ordered trace, including empty streams."""
    name, *fields = next(lines).split()
    assert name == tag
    return fields


def _words(lines: Iterator[str]) -> None:
    """Check per-word and reduced counts, signed correlation, binding and masked STDP."""
    rows = np.array([_row(lines, "word") for _ in range(5)], dtype=np.uint32)
    a, b, weights, counts, bound, updated = rows.T
    np.testing.assert_array_equal(counts, np.bitwise_count(a))
    np.testing.assert_array_equal(bound, np.bitwise_xor(a, b))
    potentiated = weights | (a & b & np.uint32(0xF0F0F0F1))
    np.testing.assert_array_equal(updated, potentiated & ~(a & ~b & np.uint32(0x0F0F0F0F)))
    ones = int(counts.sum())
    both = int(np.bitwise_count(a & b).sum())
    size = a.size * 32
    assert list(map(int, _row(lines, "total"))) == [
        ones,
        size * both - ones * int(np.bitwise_count(b).sum()),
        ones * (size - ones),
    ]


def _streams(lines: Iterator[str]) -> None:
    """Use tap parity and little-endian packing to verify continuation and padded tails."""
    for seed in (0, 1, 0xACE1, 65535):
        state = seed or 0xACE1
        for count in (0, 1, 31, 32, 33, 65):
            bits = np.zeros(((count + 31) // 32) * 32, dtype=np.uint8)
            for index in range(count):
                state = (state >> 1) | (((state & 0x2D).bit_count() % 2) << 15)
                bits[index] = state < 32768
            expected = np.packbits(bits, bitorder="little").view("<u4")
            assert list(map(int, _row(lines, "stream"))) == [seed, count, state, expected.size]
            actual = [int(_row(lines, "packed")[0]) for _ in expected]
            np.testing.assert_array_equal(actual, expected)


def _bcm(lines: Iterator[str]) -> None:
    """Check both clipping bounds and the threshold reset against two implementations."""
    synapse = BCMSynapse()
    weight, theta = np.float64(0.5), np.float64(0.1)
    for post in (0.05, 1.0, 1000.0, 1.0, 0.0, 0.5):
        rate, observed, threshold = map(float, _row(lines, "bcm"))
        assert rate == post
        weight = np.clip(weight + 0.01 * post * (post - theta), 0.0, 1.0)
        theta += (post**2 - theta) * 0.5 / 1000.0
        native = synapse.step(2.0, post, 0.5)
        np.testing.assert_allclose(
            [[observed, threshold], [native, synapse.theta_m]],
            [[weight, theta], [weight, theta]],
            rtol=1e-13,
            atol=1e-15,
        )
    synapse.reset()
    assert list(map(float, _row(lines, "reset"))) == [synapse.weight, synapse.theta_m]


def _refusals(lines: Iterator[str]) -> None:
    """Every unusable value is refused by the name of its argument; the limits are accepted."""
    non_negative = ("eta", "theta_init", "pre_rate", "post_rate")
    expected = {name: f"{name} must be finite and non-negative" for name in non_negative}
    expected |= {name: f"{name} must be finite and positive" for name in ("tau_theta", "dt")}
    expected["finite"] = "weight and bounds must be finite"
    expected["ordered"] = "weight must be within ordered bounds"
    expected["limits"] = "accepted"
    tags = ["limits"] * 2
    tags += ["eta", "tau_theta", "theta_init", "pre_rate", "post_rate", "dt"] * 3
    tags += ["tau_theta", "dt", *["finite"] * 3, *["ordered"] * 3]
    for tag in tags:
        assert " ".join(_row(lines, tag)) == expected[tag]


def test_mojo_bundle() -> None:
    """Run all six kernels once without a fallback or a toolchain-dependent skip."""
    driver = Path(__file__).with_name("mojo_vectors.mojo").resolve()
    source = driver.parents[2] / "src/sc_neurocore/accel/mojo"
    command = pin_isa(
        [
            os.environ.get("MOJO_BIN", "mojo"),
            "run",
            "-I",
            str(source),
            "-I",
            str(source / "kernels"),
            str(driver),
        ]
    )
    output = subprocess.check_output(command, text=True, timeout=time_limit(180))
    lines = iter(output.splitlines())
    _words(lines)
    _streams(lines)
    _bcm(lines)
    _refusals(lines)
    assert not list(lines)
