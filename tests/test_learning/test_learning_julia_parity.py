# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Julia autonomous-learning parity tests

"""Source contracts and live parity for the Julia autonomous-learning bridge."""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess

import pytest

from sc_neurocore._native.learning_bridge import RULE_STDP, RustPlasticityRule, is_available
from tests.julia_requirement import require_julia_executable
from tests.studio_linked_installation import REPOSITORY, run_in_installation

REPO_ROOT = Path(__file__).resolve().parents[2]
JULIA_BRIDGE = REPO_ROOT / "src/sc_neurocore/accel/julia/_native/learning_bridge.jl"
FFI_AVAILABLE = is_available()
JULIA_SCRIPT = """
include("src/sc_neurocore/accel/julia/_native/learning_bridge.jl")
using .LearningBridgeAccel

if !LearningBridgeAccel.is_available()
    println("NO_FFI")
    exit()
end

rule = LearningBridgeAccel.RustPlasticityRule(
    LearningBridgeAccel.RULE_STDP, 0.5f0, 0.1f0, 0.05f0
)
LearningBridgeAccel.step(rule, true, false, 0.0f0)
LearningBridgeAccel.step(rule, false, true, 0.0f0)

try
    LearningBridgeAccel.step_batched(rule, Bool[true], Bool[false, true], Float32[0.0])
    println("UNSAFE_BATCH_ACCEPTED")
catch error
    println(error isa DimensionMismatch ? "SAFE_BATCH_REJECTED" : "WRONG_BATCH_ERROR")
end

# Memory that another program filled: a byte that is no Bool, in an array that says it is one.
learner = LearningBridgeAccel.RustEligentLearner()
memory = UInt8[0x02]
unclear = unsafe_wrap(Array, Ptr{Bool}(pointer(memory)), 1)
for (object, name) in ((rule, "step_rule_batched"), (learner, "step_learner_batched"))
    try
        GC.@preserve memory LearningBridgeAccel.step_batched(
            object, unclear, Bool[true], Float32[0.0]
        )
        println("UNSAFE_BATCH_ACCEPTED")
    catch error
        println(error isa ArgumentError && occursin(name, error.msg) ? "UNCLEAR_BYTE_REJECTED" : "WRONG_BATCH_ERROR")
    end
end
LearningBridgeAccel.destroy_learner(learner)

println(LearningBridgeAccel.weight(rule))
LearningBridgeAccel.destroy_rule(rule)
"""


def _run_julia() -> subprocess.CompletedProcess[str]:
    """Execute Julia from the repository root with the current native path."""
    return subprocess.run(
        [require_julia_executable(), "--startup-file=no", "-e", JULIA_SCRIPT],
        cwd=REPO_ROOT,
        env=dict(os.environ),
        capture_output=True,
        text=True,
        check=False,
    )


def _julia_weight(result: subprocess.CompletedProcess[str]) -> float:
    """Parse a successful, length-safe Julia parity result."""
    assert result.returncode == 0, (
        "Julia autonomous-learning script failed.\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    lines = result.stdout.strip().splitlines()
    assert lines and lines[-1] != "NO_FFI", "Julia could not load the Rust FFI"
    assert "SAFE_BATCH_REJECTED" in lines
    assert "UNSAFE_BATCH_ACCEPTED" not in lines
    try:
        return float(lines[-1])
    except ValueError as exc:
        raise AssertionError(f"Julia output is not a weight: {lines[-1]!r}") from exc


def test_julia_bridge_uses_explicit_library_override() -> None:
    """Lock Julia parity to the same fresh library as Python and Go."""
    source = JULIA_BRIDGE.read_text(encoding="utf-8")
    assert 'get(ENV, "SC_NEUROCORE_LIB_PATH", _DEFAULT_LIB_PATH)' in source


def test_julia_bridge_validates_constructor_and_step_domains() -> None:
    """Lock rule, finite-number, timestep, and live-handle checks."""
    source = JULIA_BRIDGE.read_text(encoding="utf-8")
    assert "require_rule_type(rule_type)" in source
    assert "require_weight(weight)" in source
    assert 'require_positive("dt", dt)' in source
    assert 'require_live("plasticity rule", s.ptr)' in source
    assert "ptr != C_NULL || error" in source


def test_julia_bridge_validates_equal_nonempty_batches() -> None:
    """Prevent Julia vectors from exposing out-of-bounds Rust slices."""
    source = JULIA_BRIDGE.read_text(encoding="utf-8")
    assert "count = require_equal_nonempty(pre_spikes, post_spikes, rewards)" in source
    assert "count = require_equal_nonempty(fired, pre_spikes, global_rewards)" in source
    assert "learning vectors must have equal lengths" in source


@pytest.mark.parametrize(
    ("result", "message"),
    [
        (subprocess.CompletedProcess(["julia"], 1, "", "compile failed"), "failed"),
        (subprocess.CompletedProcess(["julia"], 0, "", ""), "could not load"),
        (subprocess.CompletedProcess(["julia"], 0, "NO_FFI\n", ""), "could not load"),
        (
            subprocess.CompletedProcess(["julia"], 0, "UNSAFE_BATCH_ACCEPTED\n0.5\n", ""),
            "SAFE_BATCH_REJECTED",
        ),
        (
            subprocess.CompletedProcess(["julia"], 0, "SAFE_BATCH_REJECTED\nnot-float\n", ""),
            "not a weight",
        ),
    ],
)
def test_julia_weight_rejects_broken_results(
    result: subprocess.CompletedProcess[str], message: str
) -> None:
    """Keep setup and safety failures visible instead of silently skipping."""
    with pytest.raises(AssertionError, match=message):
        _julia_weight(result)


@pytest.mark.parametrize(
    ("required", "kind", "told"),
    [("", "Skipped", "not on PATH"), ("1", "RuntimeError", "SC_NEUROCORE_REQUIRE_JULIA=1")],
    ids=["a run that can do without", "a run that requires it"],
)
def test_run_julia_reports_missing_toolchain(
    tmp_path: Path, required: str, kind: str, told: str
) -> None:
    """Where no folder of PATH has a Julia, the run skips, or fails when it requires one."""
    answer = run_in_installation(
        REPOSITORY / "src",
        """
import json, sys
import pytest
sys.path.append(sys.argv[1])
from tests.test_learning.test_learning_julia_parity import _run_julia
try:
    answer = {"kind": "ran", "told": _run_julia().stdout}
except BaseException as refused:
    answer = {"kind": type(refused).__name__, "told": str(refused)}
print(json.dumps(answer))
""",
        str(REPOSITORY),
        environment={"PATH": str(tmp_path), "SC_NEUROCORE_REQUIRE_JULIA": required},
    )
    assert answer["kind"] == kind
    assert told in answer["told"]


@pytest.mark.skipif(not FFI_AVAILABLE, reason="Rust FFI not available")
def test_julia_python_learning_parity() -> None:
    """Compare Julia and Python over the same two-event STDP trace."""
    rule = RustPlasticityRule(rule_type=RULE_STDP, weight=0.5, param_a=0.1, param_b=0.05)
    rule.step(True, False)
    rule.step(False, True)
    answer = _run_julia()
    julia_weight = _julia_weight(answer)
    assert answer.stdout.splitlines().count("UNCLEAR_BYTE_REJECTED") == 2
    assert math.isclose(rule.weight, julia_weight, rel_tol=1e-5)
