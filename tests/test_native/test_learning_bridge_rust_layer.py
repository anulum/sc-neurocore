# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the parallel rule layer in the compiled library

"""Values, stored states and ownership of the parallel rule layer, answered by the library."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from learning_bridge_support import NO_STATE, NO_STATE_SIZE, faulty_library

from sc_neurocore._native.learning_validation import MAX_U64
from tests.studio_linked_installation import REPOSITORY, run_in_installation

Beside = Callable[[Path | None], ModuleType]

#: A layer that the host cannot hold, and one for which a process may not reserve the memory.
LARGE_LAYERS = """
import json, resource
from pathlib import Path
from sc_neurocore._host_memory import host_memory_share
from sc_neurocore._native import learning_bridge as bridge
used = int(Path("/proc/self/statm").read_text().split()[0]) * resource.getpagesize()
resource.setrlimit(resource.RLIMIT_AS, (used + 2**29, used + 2**29))
answers = {}
for name, count in {"host": host_memory_share() // 80 + 1, "process": 40_000_000}.items():
    try:
        bridge.RustRuleLayer(count)
    except Exception as refusal:
        answers[name] = [type(refusal).__name__, str(refusal)]
print(json.dumps(answers))
"""


#: A layer steps on worker threads. Here none can start, as each asks for more than all addresses.
NO_THREADS = """
import json
from sc_neurocore._native import learning_bridge as bridge
events = ([True] * 3, [False] * 3, [0.0] * 3)
answers = {}
with bridge.RustRuleLayer(3) as layer, bridge.RustPlasticityRule(weight=0.25) as rule:
    for name, call in {
        "step": lambda: layer.step(*events),
        "again": lambda: layer.step(*events),
        "odds": lambda: layer.step_analog(*events, seed=1),
        "weights": layer.get_weights,
        "state": layer.get_state_dict,
        "reset": layer.reset,
    }.items():
        try:
            call()
        except Exception as failure:
            answers[name] = [type(failure).__name__, str(failure).partition(" or ")[0]]
    rule.step(True, False)
    answers["rule"] = rule.weight
print(json.dumps(answers))
"""


def _events(count: int, seed: int) -> tuple[np.ndarray[Any, Any], ...]:
    """Return random spikes before and after and rewards for one step of a layer."""
    rng = np.random.default_rng(seed)
    return rng.random(count) < 0.5, rng.random(count) < 0.5, rng.normal(0.0, 0.3, count)


@pytest.mark.parametrize("rule_type", [0, 1, 2, 3])
def test_a_layer_is_its_rules_side_by_side(learning: ModuleType, rule_type: int) -> None:
    """Thirty steps of a layer of five end at the weights of five rules on their own."""
    settings = {"rule_type": rule_type, "weight": 0.5, "param_a": 0.05, "param_b": 10.0}
    rules = [learning.RustPlasticityRule(**settings) for _ in range(5)]
    with learning.RustRuleLayer(5, **settings) as layer:
        for seed in range(30):
            pre, post, rewards = _events(5, seed)
            layer.step(pre, post, rewards, dt=0.5)
            for rule, *event in zip(rules, pre, post, rewards, strict=True):
                rule.step(bool(event[0]), bool(event[1]), dt=0.5, reward=float(event[2]))
        assert layer.get_weights().tolist() == [rule.weight for rule in rules]
        assert len(set(layer.get_weights().tolist())) > 1


def test_a_reset_of_the_layer_forgets_the_spikes_and_keeps_the_weights(
    learning: ModuleType,
) -> None:
    """After a reset the answers find no spikes before them."""
    with learning.RustRuleLayer(3, weight=0.25, param_a=0.1) as layer:
        layer.step([True] * 3, [False] * 3, [0.0] * 3, dt=2.0)
        layer.reset()
        layer.step([False] * 3, [True] * 3, [0.0] * 3, dt=2.0)
        assert layer.get_weights().tolist() == [0.25] * 3


@pytest.mark.parametrize(
    ("event", "match"),
    [
        (([True], [False] * 3, [0.0] * 3), "pre_spikes must have length 3"),
        (([True] * 3, [False], [0.0] * 3), "post_spikes must have length 3"),
        (([True] * 3, [False] * 3, [0.0]), "rewards must have length 3"),
        (([True] * 3, [False] * 3, [0.0, np.nan, 0.0]), "finite"),
        (([True] * 3, [False] * 3, [0.0] * 3, 0.0), "dt"),
    ],
)
def test_a_layer_refuses_a_wrong_step_and_stays_as_it_was(
    learning: ModuleType, event: tuple[Any, ...], match: str
) -> None:
    """Vectors of another length and numbers without a meaning never reach the library."""
    with learning.RustRuleLayer(3) as layer:
        before = layer.get_state_dict()
        with pytest.raises(ValueError, match=match):
            layer.step(*event)
        assert layer.get_state_dict() == before


def test_a_layer_refuses_a_byte_that_is_no_boolean(learning: ModuleType) -> None:
    """Numpy takes a buffer as booleans without a look at its bytes; the library looks."""
    wrong, right = np.frombuffer(b"\x01\x02\x00", dtype=np.bool_), [True, False, True]
    with learning.RustRuleLayer(3) as layer:
        before = layer.get_state_dict()
        for pre, post in ((wrong, right), (right, wrong)):
            with pytest.raises(ValueError, match="refused the arguments of step_rule_layer"):
                layer.step(pre, post, [0.0] * 3)
        assert layer.get_state_dict() == before


def test_a_failure_inside_the_library_leaves_the_interpreter_alive() -> None:
    """The layer says that it failed, from then on in every call, and another object goes on."""
    inside = "libautonomous_learning failed in "
    assert run_in_installation(
        REPOSITORY / "src", NO_THREADS, environment={"RUST_MIN_STACK": str(1 << 47)}
    ) == {
        "step": ["RuntimeError", f"{inside}step_rule_layer"],
        "again": ["RuntimeError", f"{inside}step_rule_layer"],
        "odds": ["RuntimeError", f"{inside}step_rule_layer_analog"],
        "weights": ["RuntimeError", f"{inside}get_rule_layer_weights"],
        "state": ["RuntimeError", "Rust rule-layer state size query failed"],
        "reset": ["RuntimeError", f"{inside}reset_rule_layer"],
        "rule": 0.25,
    }


@pytest.mark.parametrize(
    "wrong",
    [{"count": 0}, {"rule_type": 9}, {"weight": -0.1}, {"param_a": -0.1}, {"param_b": np.inf}],
)
def test_a_layer_refuses_a_setting_outside_its_range(
    learning: ModuleType, wrong: dict[str, float]
) -> None:
    """The refusal names the setting."""
    with pytest.raises(ValueError, match=next(iter(wrong))):
        learning.RustRuleLayer(**{"count": 3, **wrong})


def test_a_layer_that_finds_no_memory_is_refused() -> None:
    """By its size where the host cannot hold it, and by the library where the process may not.

    The program limits its own memory first, so a missing refusal ends the program and not the host.
    """
    answers = run_in_installation(REPOSITORY / "src", LARGE_LAYERS)
    assert answers["host"][0] == "ValueError"
    assert "more than half of the memory of this host" in answers["host"][1]
    assert answers["process"] == ["RuntimeError", "Rust rule-layer construction failed"]


def _sampled(layer: Any, seed: int | None) -> bytes:
    """Sample one step with even odds and return the state that it leaves."""
    odds = np.full(64, 0.5)
    layer.reset()
    layer.step_analog(odds, odds, np.zeros(64), seed=seed)
    state: bytes = layer.get_state_dict()["mem_buffer"]
    return state


def test_a_stated_seed_repeats_a_step_until_a_shared_seed_is_set(learning: ModuleType) -> None:
    """The seed of the call decides alone; under a shared seed the place in the sequence does."""
    with learning.RustRuleLayer(64) as one:
        assert _sampled(one, 77) == _sampled(one, 77) != _sampled(one, 78)
        assert _sampled(one, None) != _sampled(one, None)
        learning.set_deterministic_mode(9)
        assert _sampled(one, 77) != _sampled(one, 77)
    with learning.RustRuleLayer(64) as one, learning.RustRuleLayer(64) as other:
        assert [_sampled(one, 77) for _ in range(3)] == [_sampled(other, 88) for _ in range(3)]


def test_the_counter_of_the_samples_is_stored_and_starts_again_after_its_end(
    learning: ModuleType,
) -> None:
    """A state brings the counter with it, an old one without a counter starts at 42."""
    odds = [0.1, 0.5, 0.9]
    with learning.RustRuleLayer(3) as layer:
        state = layer.get_state_dict()
        assert state.pop("analog_seed_counter") == 42
        layer.load_state_dict({**state, "analog_seed_counter": MAX_U64})
        assert layer.get_state_dict()["analog_seed_counter"] == MAX_U64
        layer.step_analog(odds, odds, [0.0] * 3)
        assert layer.get_state_dict()["analog_seed_counter"] == 0
        layer.load_state_dict(state)
        assert layer.get_state_dict()["analog_seed_counter"] == 42


def test_wrong_odds_and_seeds_are_refused(learning: ModuleType) -> None:
    """Odds end at one and a seed has no sign; the counter does not move."""
    with learning.RustRuleLayer(3) as layer:
        with pytest.raises(ValueError, match="probabilities"):
            layer.step_analog([0.0, 1.1, 0.0], [0.0] * 3, [0.0] * 3)
        with pytest.raises(ValueError, match="seed"):
            layer.step_analog([0.0] * 3, [0.0] * 3, [0.0] * 3, seed=-1)
        assert layer.get_state_dict()["analog_seed_counter"] == 42


def _trained(bridge: ModuleType) -> Any:
    """Return a layer of three after four random steps."""
    layer = bridge.RustRuleLayer(3, rule_type=2, param_a=0.1, param_b=10.0)
    for seed in range(4):
        layer.step(*_events(3, seed), dt=0.5)
    return layer


def test_a_stored_layer_goes_on_where_it_was(learning: ModuleType, tmp_path: Path) -> None:
    """The dictionary and the file bring back weights and traces: the next steps are the same."""
    path = tmp_path / "layer.state"
    with (
        _trained(learning) as original,
        learning.RustRuleLayer(3) as from_state,
        learning.RustRuleLayer(3, rule_type=2, param_a=0.1, param_b=10.0) as from_file,
    ):
        from_state.load_state_dict(original.get_state_dict())
        assert original.save(str(path)) is True and from_file.load(str(path)) is True
        for seed in range(4, 8):
            for layer in (original, from_state, from_file):
                layer.step(*_events(3, seed), dt=0.5)
        expected = original.get_weights().tolist()
        assert from_state.get_weights().tolist() == from_file.get_weights().tolist() == expected
        assert expected != [0.5] * 3
        with pytest.raises(FileNotFoundError):
            from_file.load(str(tmp_path / "missing.state"))
        assert from_file.get_weights().tolist() == expected


def _with(**changed: object) -> Callable[[dict[str, object]], dict[str, object]]:
    """Return a change of a stored state."""
    return lambda state: {**state, **changed}


@pytest.mark.parametrize(
    ("change", "refusal", "match"),
    [
        (lambda state: {}, ValueError, "missing fields: count, rule_type"),
        (_with(mem_buffer="text"), TypeError, "bytes-like"),
        (_with(mem_buffer=b""), ValueError, "must not be empty"),
        (_with(count=0), ValueError, "count"),
        (_with(rule_type=8), ValueError, "rule_type"),
        (_with(weight=2.0), ValueError, "weight"),
        (_with(param_a=-1.0), ValueError, "param_a"),
        (_with(analog_seed_counter=-1), ValueError, "analog_seed_counter"),
        (_with(analog_seed_counter=1 << 64), ValueError, "analog_seed_counter"),
        (_with(analog_seed_counter=True), TypeError, "analog_seed_counter"),
        (_with(analog_seed_counter="42"), TypeError, "analog_seed_counter"),
        (_with(mem_buffer=b"SCAL-state"), ValueError, "invalid or incompatible"),
        (_with(count=4), ValueError, "invalid or incompatible"),
        (_with(rule_type=1), ValueError, "invalid or incompatible"),
        (
            lambda state: {**state, "mem_buffer": state["mem_buffer"][:-1]},
            ValueError,
            "invalid or incompatible",
        ),
    ],
)
def test_a_state_that_is_refused_changes_nothing(
    learning: ModuleType,
    change: Callable[[dict[str, Any]], dict[str, Any]],
    refusal: type[Exception],
    match: str,
) -> None:
    """The metadata is checked before the library is asked, the bytes are checked by the library."""
    with _trained(learning) as layer:
        before = layer.get_state_dict()
        with pytest.raises(refusal, match=match):
            layer.load_state_dict(change(before))
        assert layer.get_state_dict() == before


@pytest.mark.parametrize(
    ("fault", "match"), [(NO_STATE_SIZE, "size query failed"), (NO_STATE, "serialisation failed")]
)
def test_a_library_that_gives_no_state_is_named(
    learning_with: Beside, learning_library: Path, tmp_path: Path, fault: str, match: str
) -> None:
    """Neither a missing size nor missing bytes end in an empty state."""
    bridge = learning_with(faulty_library(learning_library, tmp_path, fault))
    with bridge.RustRuleLayer(3) as layer, pytest.raises(RuntimeError, match=match):
        layer.get_state_dict()


def test_a_closed_layer_refuses_every_call_and_takes_a_state_again(learning: ModuleType) -> None:
    """The library no longer holds the layer; a stored state builds a new one in its place."""
    layer = _trained(learning)
    weights, state = layer.get_weights().tolist(), layer.get_state_dict()
    layer.close()
    layer.close()
    events = ([True] * 3, [False] * 3, [0.0] * 3)
    for call in (
        layer.get_weights,
        layer.reset,
        layer.get_state_dict,
        lambda: layer.step(*events),
        lambda: layer.step_analog(*events),
        layer.__enter__,
    ):
        with pytest.raises(RuntimeError, match="native learning handle is closed"):
            call()
    layer.load_state_dict(state)
    assert layer.get_weights().tolist() == weights
    layer.close()


def test_a_state_needs_a_library(learning: ModuleType, learning_with: Beside) -> None:
    """A stored layer that is unpacked where the library is missing names the reason."""
    with _trained(learning) as layer:
        state = layer.get_state_dict()
    absent = learning_with(None).RustRuleLayer
    with pytest.raises(RuntimeError, match="libautonomous_learning is not available"):
        absent.__new__(absent).__setstate__(state)
