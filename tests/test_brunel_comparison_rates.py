# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the rates that the Brunel comparison program gives

"""Test that the comparison program runs one network in every variant that claims to be it."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

from tests.brunel_translator_support import BrunelParams

# The support module puts the folder of the benchmark programs on the import path.
comparison = import_module("snn_comparison")
NETWORK = BrunelParams(n_exc=100, n_inh=25, sim_ms=100.0)


@pytest.fixture(scope="module")
def reference() -> float:
    """Give the rate (Hz) of the neurons in floating point."""
    rate = float(comparison.run_v1_stochastic_lif(NETWORK).mean_rate_hz)
    assert 90.0 < rate < 130.0
    return rate


@pytest.mark.parametrize(
    ("variant", "tolerance"),
    [("v4", 0.05), ("v9", 0.05), ("v10", 0.05), ("v11", 0.05), ("v14", 0.05), ("v20", 0.0)],
)
def test_a_translation_keeps_the_rate(reference: float, variant: str, tolerance: float) -> None:
    """Bitstream synapses, 12 bits after the point and an exact leak change little."""
    rate = comparison.VARIANTS[variant](NETWORK).mean_rate_hz
    assert rate == pytest.approx(reference, rel=tolerance, abs=0.0)


def test_eight_bits_after_the_point_raise_the_rate(reference: float) -> None:
    """The leak is rounded from 1.28 to 1 of 256, so the membrane keeps more of its input."""
    rate = comparison.run_v3_fixed_point(NETWORK).mean_rate_hz
    assert 1.05 * reference < rate < 1.25 * reference


@pytest.mark.parametrize("bitstream_length", [256, 4096])
def test_the_ones_of_a_weight_bitstream_give_the_jump(bitstream_length: int) -> None:
    """On average a connection has the jump of its weight, and a longer stream varies less."""
    scale = NETWORK.v_threshold / bitstream_length
    rng = np.random.default_rng(3)
    jumps = comparison.bitstream_jumps(
        NETWORK,
        lambda probability, count: rng.binomial(bitstream_length, probability, count),
        bitstream_length,
        scale,
    )
    for block, weight in ((jumps[:100], 0.1), (-jumps[100:], 0.5)):
        connections = block.size * NETWORK.conn_prob
        spread = np.sqrt(weight * scale / connections)
        assert block.sum() / connections == pytest.approx(weight, abs=0.1 * weight + 4 * spread)
        assert block.min() == 0.0
    assert np.diag(jumps).tolist() == [0.0] * NETWORK.n_total


def test_a_weight_above_the_range_fills_the_bitstream() -> None:
    """A jump larger than the threshold is the longest one that a bitstream can give."""
    strong = BrunelParams(n_exc=20, n_inh=20, weight_exc=5.0, conn_prob=0.5)
    jumps = comparison.bitstream_jumps(
        strong, lambda probability, count: np.full(count, 256 * probability), 256, 20.0 / 256
    )
    assert np.unique(jumps[:20]).tolist() == [0.0, 5.0]
    assert np.unique(jumps[20:]).tolist() == [-20.0, 0.0]


def test_the_record_says_what_a_variant_measured(tmp_path: Path) -> None:
    """A layer of probabilities has no spike rate, and a variant without its device did not run."""
    record = tmp_path / "comparison.json"
    program = Path(str(comparison.__file__))
    arguments = ["--variant", "v17", "--variant", "v19", "--sim-ms", "2", "--json", str(record)]
    done = subprocess.run(
        [sys.executable, str(program), *arguments],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    layer, device = json.loads(record.read_text(encoding="utf-8"))
    assert (layer["status"], layer["domain"], layer["mean_rate_hz"]) == ("ok", "probability", 0.0)
    assert 0.0 <= layer["mean_output_prob"] <= 1.0
    assert (device["status"], device["reason"]) == ("skipped", "no CUDA device for PyTorch")
    assert "v19... SKIPPED (no CUDA device for PyTorch)" in done.stdout
