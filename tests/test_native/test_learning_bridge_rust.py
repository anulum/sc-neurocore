# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the scalar learning rules in the compiled library

"""Values, refusals and ownership of the scalar rules, answered by the compiled library."""

from __future__ import annotations

import ctypes as ct
import math
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from learning_bridge_support import NOTHING, STATUS_ONLY, faulty_library

Beside = Callable[[Path | None], ModuleType]

#: Writes down what a step was called with and hands it on to the library.
LISTENING = """
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdbool.h>
#include <stdint.h>
static float seen[4];
typedef uint32_t (*step)(void *, bool, bool, float, float);
uint32_t step_learner(void *learner, bool fired, bool pre, float reward, float dt) {
    seen[0] = fired; seen[1] = pre; seen[2] = reward; seen[3] = dt;
    return ((step)dlsym(RTLD_NEXT, "step_learner"))(learner, fired, pre, reward, dt);
}
const float *last_step(void) { return seen; }
"""


def test_the_online_rule_follows_its_fixed_point_arithmetic(learning: ModuleType) -> None:
    """Both spikes at once fill the traces of 12 bits and the eligibility, whose sign takes one bit.

    The weight moves by reward times eligibility, and a trace fades by its own sixteenth.
    """
    trace, eligibility = (1 << 12) - 1, (1 << 11) - 1
    with learning.RustOnlineO1Synapse() as synapse:
        first = synapse.step(pre_spike=True, post_spike=True, reward=1)
        assert (first.weight, first.eligibility) == (eligibility >> 4, eligibility)
        assert (first.pre_trace, first.post_trace) == (trace, trace)
        later = synapse.step(pre_spike=False, post_spike=False, reward=0)
        assert (later.weight, later.eligibility) == (first.weight, eligibility - (eligibility >> 4))
        assert later.pre_trace == later.post_trace == trace - (trace >> 4)


def test_the_online_rule_saturates_what_goes_beyond_its_bits(learning: ModuleType) -> None:
    """A weight ends at 16 bits and a reward at 8, however large the numbers are."""
    eligibility = (1 << 11) - 1
    with learning.RustOnlineO1Synapse(initial_weight=(1 << 32) + 1) as synapse:
        assert synapse.step(pre_spike=False, post_spike=False, reward=0).weight == 0xFFFF
        lowered = synapse.step(pre_spike=True, post_spike=True, reward=-(1 << 40))
        assert lowered.weight == 0xFFFF - (128 * eligibility >> 4)
    with learning.RustOnlineO1Synapse() as synapse:
        raised = synapse.step(pre_spike=True, post_spike=True, reward=1 << 40)
        assert raised.weight == 127 * eligibility >> 4


def test_the_state_of_the_online_rule_is_a_weight_and_three_traces(learning: ModuleType) -> None:
    """The library counts the bits of the configuration it was given."""
    for weight_bits, trace_bits in ((16, 12), (8, 12), (31, 30), (1, 2)):
        with learning.RustOnlineO1Synapse(weight_bits=weight_bits, trace_bits=trace_bits) as one:
            assert one.per_synapse_state_bits == weight_bits + 3 * trace_bits


@pytest.mark.parametrize(
    "wrong",
    [
        {"weight_bits": 0},
        {"trace_bits": 1},
        {"reward_bits": 31},
        {"learning_shift": 31},
        {"trace_decay_shift": 31},
        {"initial_weight": -1},
    ],
)
def test_the_online_rule_refuses_a_width_it_cannot_have(
    learning: ModuleType, wrong: dict[str, int]
) -> None:
    """The refusal names the setting."""
    with pytest.raises(ValueError, match=next(iter(wrong))):
        learning.RustOnlineO1Synapse(**wrong)


def test_the_online_rule_refuses_events_of_another_kind(learning: ModuleType) -> None:
    """A number is no spike and a fraction is no reward; the state stays as it was."""
    with learning.RustOnlineO1Synapse(initial_weight=7) as synapse:
        with pytest.raises(TypeError, match="pre_spike"):
            synapse.step(pre_spike=1, post_spike=False, reward=0)
        with pytest.raises(TypeError, match="reward"):
            synapse.step(pre_spike=True, post_spike=False, reward=1.5)
        still = synapse.step(pre_spike=False, post_spike=False, reward=127)
        assert (still.weight, still.pre_trace) == (7, 0)


def test_spike_timing_moves_the_weight_by_its_formula(learning: ModuleType) -> None:
    """A spike before the answer strengthens by A exp(-dt/20), after it weakens by half of that."""
    trace = 0.1 * math.exp(-2.0 / 20.0)
    for first, second, expected in (
        ((True, False), (False, True), 0.5 + trace),
        ((False, True), (True, False), 0.5 - trace / 2),
    ):
        with learning.RustPlasticityRule(weight=0.5, param_a=0.1) as rule:
            rule.step(*first, dt=2.0)
            assert rule.weight == 0.5
            rule.step(*second, dt=2.0)
            assert rule.weight == pytest.approx(expected, abs=1e-6)


def test_a_reset_forgets_the_spike_and_keeps_the_weight(learning: ModuleType) -> None:
    """After a reset the answer finds no spike before it."""
    with learning.RustPlasticityRule(weight=0.25, param_a=0.1) as rule:
        rule.step(True, False, dt=2.0)
        rule.reset()
        rule.step(False, True, dt=2.0)
        assert rule.weight == 0.25


@pytest.mark.parametrize("rule_type", [0, 1, 2, 3])
def test_a_batch_is_the_same_as_its_steps(learning: ModuleType, rule_type: int) -> None:
    """A hundred random steps in one call end at the weight of a hundred calls, for each rule."""
    rng = np.random.default_rng(rule_type)
    pre, post = rng.random((2, 100)) < 0.4
    rewards = rng.normal(0.0, 0.3, 100).astype(np.float32)
    settings = {"rule_type": rule_type, "weight": 0.5, "param_a": 0.05, "param_b": 10.0}
    with (
        learning.RustPlasticityRule(**settings) as single,
        learning.RustPlasticityRule(**settings) as batched,
    ):
        for before, after, reward in zip(pre, post, rewards, strict=True):
            single.step(bool(before), bool(after), dt=0.5, reward=float(reward))
        batched.step_batched(pre, post, rewards, dt=0.5)
        assert batched.weight == single.weight != 0.5


@pytest.mark.parametrize(
    "wrong",
    [
        {"rule_type": 7},
        {"weight": 1.1},
        {"param_a": -1.0},
        {"param_b": float("nan")},
        {"param_a": 1e39},
    ],
)
def test_a_rule_refuses_a_setting_outside_its_range(
    learning: ModuleType, wrong: dict[str, float]
) -> None:
    """The refusal names the setting, also where only 32 bits make it infinite."""
    with pytest.raises(ValueError, match=next(iter(wrong))):
        learning.RustPlasticityRule(**wrong)


def test_a_rule_refuses_wrong_steps_and_stays_as_it_was(learning: ModuleType) -> None:
    """Wrong kinds, lengths and numbers never reach the library."""
    with learning.RustPlasticityRule(weight=0.5, param_a=0.1) as rule:
        rule.step(True, False, dt=2.0)
        for refusal, match, call in (
            (TypeError, "pre_spike", lambda: rule.step(1, True)),
            (ValueError, "dt", lambda: rule.step(False, True, dt=0.0)),
            (ValueError, "dt must be > 0 as", lambda: rule.step(False, True, dt=1e-60)),
            (ValueError, "reward", lambda: rule.step(False, True, reward=float("nan"))),
            (ValueError, "reward", lambda: rule.step(False, True, reward=1e39)),
            (ValueError, "length", lambda: rule.step_batched([True], [False, True], [0.0])),
            (
                ValueError,
                "one-dimensional",
                lambda: rule.step_batched(np.ones((1, 1), dtype=bool), [False], [0.0]),
            ),
        ):
            with pytest.raises(refusal, match=match):
                call()
        rule.step(False, True, dt=2.0)
        assert rule.weight == pytest.approx(0.5 + 0.1 * math.exp(-0.1), abs=1e-6)


def test_a_batch_with_a_byte_that_is_no_boolean_is_refused(learning: ModuleType) -> None:
    """Numpy takes a buffer as booleans without a look at its bytes; the library looks."""
    wrong = np.frombuffer(b"\x01\x02", dtype=np.bool_)
    right = [False, True]
    with learning.RustPlasticityRule(weight=0.5, param_a=0.1) as rule:
        for pre, post in ((wrong, right), (right, wrong)):
            with pytest.raises(ValueError, match="refused the arguments of step_rule_batched"):
                rule.step_batched(pre, post, [0.0, 0.0], dt=2.0)
        rule.step(False, True, dt=2.0)
        assert rule.weight == 0.5
    with learning.RustEligentLearner() as learner:
        for fired, pre in ((wrong, right), (right, wrong)):
            with pytest.raises(ValueError, match="refused the arguments of step_learner_batched"):
                learner.step_batched(fired, pre, [0.0, 0.0], dt=2.0)


@pytest.mark.parametrize(
    ("status", "refusal", "match"),
    [
        (1, ValueError, "refused the arguments of {}"),
        (2, RuntimeError, "failed in {} or in an earlier call on the same object"),
    ],
)
def test_a_call_that_did_no_work_is_reported(
    learning_with: Beside,
    learning_library: Path,
    tmp_path: Path,
    status: int,
    refusal: type[Exception],
    match: str,
) -> None:
    """What the library answers instead of 0 becomes an error with the name of the function."""
    fault = f"#define STATUS {status}\n{STATUS_ONLY}"
    bridge = learning_with(faulty_library(learning_library, tmp_path, fault))
    with bridge.RustPlasticityRule() as rule, bridge.RustEligentLearner() as learner:
        for name, call in (
            ("step_rule", lambda: rule.step(True, True)),
            ("reset_rule", rule.reset),
            ("step_learner", lambda: learner.step(True, True)),
        ):
            with pytest.raises(refusal, match=match.format(name)):
                call()
        with pytest.raises(RuntimeError, match="failed in get_rule_weight"):
            _ = rule.weight


def test_a_learner_hands_its_step_to_the_library_in_order(
    learning_with: Beside, learning_library: Path, tmp_path: Path
) -> None:
    """The learner has no value to read, so the arguments are read where the library takes them."""
    bridge = learning_with(faulty_library(learning_library, tmp_path, LISTENING))
    last_step = bridge._lib.last_step
    last_step.restype = ct.POINTER(ct.c_float)
    with bridge.RustEligentLearner() as learner:
        learner.step(True, False, global_reward=0.5, dt=0.25)
        assert last_step()[:4] == [1.0, 0.0, 0.5, 0.25]
        learner.step(False, True, global_reward=-0.125, dt=2.0)
        assert last_step()[:4] == [0.0, 1.0, -0.125, 2.0]


def test_a_learner_refuses_what_is_outside_its_range(learning: ModuleType) -> None:
    """Settings and steps are checked by name, and a right batch is taken."""
    for wrong in ({"threshold": 0.0}, {"target_rate": -0.1}, {"weight": 2.0}, {"threshold": 1e39}):
        with pytest.raises(ValueError, match=next(iter(wrong))):
            learning.RustEligentLearner(**wrong)
    with learning.RustEligentLearner() as learner:
        learner.step_batched([True, False], [False, True], [0.1, 0.2], dt=0.5)
        with pytest.raises(TypeError, match="fired"):
            learner.step(1, False)
        with pytest.raises(ValueError, match="length"):
            learner.step_batched([True], [False, True], [0.0])


def test_a_closed_owner_refuses_every_call(learning: ModuleType) -> None:
    """The library no longer holds the rule, so nothing answers for it; closing again is harmless."""
    synapse = learning.RustOnlineO1Synapse()
    rule, learner = learning.RustPlasticityRule(), learning.RustEligentLearner()
    calls = [
        lambda: synapse.step(pre_spike=True, post_spike=True, reward=1),
        lambda: synapse.per_synapse_state_bits,
        lambda: rule.step(True, True),
        lambda: rule.step_batched([True], [True], [0.0]),
        lambda: rule.weight,
        rule.reset,
        lambda: learner.step(True, True),
        lambda: learner.step_batched([True], [True], [0.0]),
        learner.__enter__,
    ]
    for owner in (synapse, rule, learner):
        owner.close()
        owner.close()
    for call in calls:
        with pytest.raises(RuntimeError, match="native learning handle is closed"):
            call()


def test_an_owner_without_a_handle_is_never_made(
    learning_with: Beside, learning_library: Path, tmp_path: Path
) -> None:
    """A library that gives nothing back ends the constructor with the reason."""
    bridge = learning_with(faulty_library(learning_library, tmp_path, NOTHING))
    for construct, refusal, match in (
        (bridge.RustOnlineO1Synapse, ValueError, "invalid online O.1. fixed-point configuration"),
        (bridge.RustPlasticityRule, RuntimeError, "Rust plasticity rule construction failed"),
        (bridge.RustEligentLearner, RuntimeError, "Rust ELIGENT learner construction failed"),
        (lambda: bridge.RustRuleLayer(3), RuntimeError, "Rust rule-layer construction failed"),
    ):
        with pytest.raises(refusal, match=match):
            construct()
