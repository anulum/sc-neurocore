# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# © Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Real Verilog arithmetic and fixed-point parity

"""Compile and simulate emitted learning RTL against integer Python state."""

from __future__ import annotations

from pathlib import Path
import random
import subprocess
from typing import Any

import pytest

from sc_neurocore.hdl_gen.online_learning_emitter import OnlineO1LearningEmitter
from sc_neurocore.learning.online_o1 import OnlineO1Config, OnlineO1Synapse
from tools.host_limits import time_limit


def _simulate(tmp_path: Path, config: OnlineO1Config, body: str, standard: str = "2012") -> str:
    """Simulate an online learning lane with the requested arithmetic settings."""
    (tmp_path / "lane.v").write_text(OnlineO1LearningEmitter(config=config).generate())
    (tmp_path / "tb.v").write_text(
        "module tb; reg clk=0, rst_n=0, step_en=0, pre_spike=0, post_spike=0; "
        f"reg signed [{config.reward_bits - 1}:0] reward=0; "
        f"wire [{config.weight_bits - 1}:0] current_weight; wire update_done; "
        "sc_online_o1_reward_stdp dut(clk,rst_n,step_en,pre_spike,post_spike,reward,"
        "current_weight,update_done); initial begin "
        "#1 clk=1; #1 clk=0; rst_n=1; " + body + " $finish; end endmodule"
    )
    compiled = subprocess.run(
        [
            "iverilog",
            "-g" + standard,
            "-Wall",
            "-s",
            "tb",
            "-o",
            str(tmp_path / "sim"),
            str(tmp_path / "lane.v"),
            str(tmp_path / "tb.v"),
        ],
        capture_output=True,
        text=True,
        timeout=time_limit(20),
        check=False,
    )
    (tmp_path / "compile.log").write_text(compiled.stdout + compiled.stderr)
    assert compiled.returncode == 0, compiled.stderr
    assert "SystemVerilog" not in compiled.stderr, compiled.stderr
    result = subprocess.run(
        ["vvp", str(tmp_path / "sim")],
        capture_output=True,
        text=True,
        timeout=time_limit(20),
        check=True,
    )
    (tmp_path / "simulation.log").write_text(result.stdout + result.stderr)
    return result.stdout


@pytest.mark.parametrize("standard", ["2001", "2005", "2012"])
def test_emitted_lane_compiles_without_language_extensions(tmp_path: Path, standard: str) -> None:
    """Every supported Verilog generation mode accepts the emitted lane without SV warnings."""
    assert "DONE" in _simulate(tmp_path, OnlineO1Config(), '$display("DONE");', standard)


@pytest.mark.parametrize("bits", [2, 12, 30])
@pytest.mark.parametrize("shift", [0, 1, 4, 30])
def test_signed_decay_matches_python_at_every_small_trace(
    tmp_path: Path, bits: int, shift: int
) -> None:
    """Real RTL preserves signed-minimum magnitude and truncation toward zero during decay."""
    cfg = OnlineO1Config(trace_bits=bits, trace_decay_shift=shift)
    lower = cfg.min_eligibility
    values = (
        list(range(lower, cfg.max_eligibility + 1))
        if bits <= 12
        else [lower, lower + 1, -12345, -1, 0, 1, 12345, cfg.max_eligibility]
    )
    body = " ".join(
        f'$display("D %0d", $signed(dut.decay_signed_trace({value})));' for value in values
    )
    observed = [
        int(line.split()[1])
        for line in _simulate(tmp_path, cfg, body).splitlines()
        if line.startswith("D ")
    ]
    reference = OnlineO1Synapse(cfg)
    expected = []
    for value in values:
        reference.eligibility = value
        expected.append(reference.step(pre_spike=False, post_spike=False, reward=0).eligibility)
    assert observed == expected


def test_complete_lane_matches_python_after_minimum_eligibility(tmp_path: Path) -> None:
    """Boundary state, seeded events, rewards and idle clocks match all Python state fields."""
    cfg = OnlineO1Config()
    rng = random.Random(482)
    events = [(0, 0, 0)] + [
        (rng.randrange(2), rng.randrange(2), rng.randrange(-128, 128)) for _ in range(100)
    ]
    reference = OnlineO1Synapse(cfg)
    reference.eligibility = cfg.min_eligibility
    expected = []
    body = [f"dut.eligibility = {cfg.min_eligibility}; step_en=1;"]
    for pre, post, reward in events:
        snap = reference.step(pre_spike=bool(pre), post_spike=bool(post), reward=reward)
        expected.append((snap.weight, snap.pre_trace, snap.post_trace, snap.eligibility, 1))
        body.append(
            f"pre_spike={pre}; post_spike={post}; reward={reward}; #1 clk=1; "
            '#1 $display("S %0d %0d %0d %0d %0d", current_weight, dut.pre_trace, '
            "dut.post_trace, $signed(dut.eligibility), update_done); #1 clk=0;"
        )
    body.append(
        'step_en=0; #1 clk=1; #1 $display("S %0d %0d %0d %0d %0d", '
        "current_weight,dut.pre_trace,dut.post_trace,$signed(dut.eligibility),"
        "update_done); #1 clk=0;"
    )
    expected.append((*expected[-1][:4], 0))
    observed = [
        tuple(map(int, line.split()[1:]))
        for line in _simulate(tmp_path, cfg, " ".join(body)).splitlines()
        if line.startswith("S ")
    ]
    assert observed == expected


@pytest.mark.parametrize("target", ["ice40", "gowin_littlebee", "generic_lut_only"])
def test_lut_only_resource_estimates_and_default_manifest(target: str) -> None:
    """Default configuration and LUT-only targets retain deterministic planning metadata."""
    emitter = OnlineO1LearningEmitter()
    estimate = emitter.estimate_resources(n_synapses=1, target=target)
    assert estimate.estimated_dsps == 0
    assert estimate.estimated_luts > emitter.estimate_resources(n_synapses=1).estimated_luts
    assert emitter.manifest(verilog_path="lane.v")["resource_estimate"] is None


@pytest.mark.parametrize("value", [True, 1.5, -1])
def test_resource_estimate_rejects_non_integer_counts(value: Any) -> None:
    """Planning rejects boolean, fractional and negative synapse counts."""
    with pytest.raises(ValueError, match="n_synapses"):
        OnlineO1LearningEmitter().estimate_resources(n_synapses=value)


@pytest.mark.parametrize("negative", [False, True])
def test_eligibility_addition_is_widened_before_saturation(tmp_path: Path, negative: bool) -> None:
    """Same-sign decay and spike delta cannot wrap before the saturation comparison."""
    cfg = OnlineO1Config()
    reference = OnlineO1Synapse(cfg)
    reference.eligibility = cfg.min_eligibility if negative else cfg.max_eligibility
    reference.pre_trace = 0 if negative else cfg.max_trace
    reference.post_trace = cfg.max_trace if negative else 0
    body = (
        f"dut.eligibility={reference.eligibility}; dut.pre_trace={reference.pre_trace}; "
        f"dut.post_trace={reference.post_trace}; pre_spike={int(negative)}; "
        f"post_spike={int(not negative)}; reward={-1 if negative else 1}; step_en=1; "
        '#1 clk=1; #1 $display("S %0d %0d",current_weight,$signed(dut.eligibility));'
    )
    snap = reference.step(pre_spike=negative, post_spike=not negative, reward=-1 if negative else 1)
    observed = [
        tuple(map(int, line.split()[1:]))
        for line in _simulate(tmp_path, cfg, body).splitlines()
        if line.startswith("S ")
    ]
    assert observed == [(snap.weight, snap.eligibility)]
