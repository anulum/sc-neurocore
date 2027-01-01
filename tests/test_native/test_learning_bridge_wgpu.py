# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the graphics-processor rule layer in the compiled library

"""Values, refusals and ownership of the WGPU rule layer on a real graphics adapter.

A graphics processor or Mesa's software Vulkan driver answers. A host without either fails here
with the reason that a user gets; ``mesa-vulkan-drivers`` provides the software one.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from learning_bridge_support import (
    NO_WEIGHTS_TAKEN,
    SOFTWARE_VARIABLE,
    STATUS_ONLY,
    faulty_library,
    library_without,
)

from sc_neurocore._native.learning_validation import RULE_BCM
from tests.studio_linked_installation import REPOSITORY, run_in_installation

Beside = Callable[[Path | None], ModuleType]

#: Which adapter a new process finds under the given environment, told by a small layer.
ADAPTER = """
import json
from sc_neurocore._native import learning_bridge as bridge
offered = bridge._lib.wgpu_storage_bytes()
try:
    with bridge.RustWgpuRuleLayer(3, weight=0.25) as layer:
        answer = layer.get_weights().tolist()
except RuntimeError as refusal:
    answer = str(refusal)
print(json.dumps({"offered": offered, "answer": answer}))
"""

#: Leaves only the named Vulkan drivers in sight, and no OpenGL.
ONLY = {"__EGL_VENDOR_LIBRARY_FILENAMES": "/nonexistent.json", "DISPLAY": "", "WAYLAND_DISPLAY": ""}


@pytest.mark.parametrize("rule_type", [0, 1, 2, 3])
def test_the_layer_computes_what_the_processor_computes(
    learning: ModuleType, rule_type: int
) -> None:
    """Twenty steps with certain spikes end at the weights of the parallel layer on the processor."""
    rate, constant = 0.05, 10.0
    settings = {"rule_type": rule_type, "weight": 0.5, "param_a": rate}
    # The processor derives the depression as half of the rate and calls the constant of a rule b;
    # the graphics layer has a name for each, and for the BCM rule it is the one of the trace.
    named = {"tau_plus": constant} if rule_type == RULE_BCM else {"tau_e": constant}
    with (
        learning.RustRuleLayer(300, **settings, param_b=constant) as processor,
        learning.RustWgpuRuleLayer(300, **settings, param_b=rate / 2, **named) as graphics,
    ):
        rng = np.random.default_rng(rule_type)
        for _ in range(20):
            pre, post = rng.random((2, 300)) < 0.4
            rewards = rng.normal(0.0, 0.3, 300)
            processor.step(pre, post, rewards, dt=0.5)
            graphics.step(pre, post, rewards, dt=0.5)
        expected = processor.get_weights()
        assert graphics.get_weights() == pytest.approx(expected, abs=2e-6)
        assert np.ptp(expected) > 1e-3


def test_a_seed_repeats_the_samples(learning: ModuleType) -> None:
    """Even odds become spikes by the seed of the call, and by the shared seed where one is set."""
    odds = np.full(256, 0.5)

    def sampled(seed: int | None) -> list[float]:
        with learning.RustWgpuRuleLayer(256, param_a=0.1, param_b=0.05) as layer:
            for _ in range(3):
                layer.step_analog(odds, odds, np.zeros(256), dt=1.0, seed=seed)
            weights: list[float] = layer.get_weights().tolist()
        return weights

    assert sampled(7) == sampled(7) != sampled(8)
    assert len(set(sampled(None))) > 1
    learning.set_deterministic_mode(19)
    assert sampled(7) == sampled(8) == sampled(None)


def test_weights_are_stored_and_restored(learning: ModuleType) -> None:
    """The state is the vector of the weights; a refused one changes nothing."""
    given = [0.25, 0.5, 0.75]
    with learning.RustWgpuRuleLayer(3, weight=0.125) as layer:
        assert layer.get_weights().tolist() == [0.125] * 3
        layer.load_state_dict({"weights": given})
        for wrong, match in (
            ({}, "missing weights"),
            ({"weights": [0.1]}, "length 3"),
            ({"weights": [-0.1, 0.2, 0.3]}, "weights must be in"),
            ({"weights": [0.1, 0.2, 1.1]}, "weights must be in"),
        ):
            with pytest.raises(ValueError, match=match):
                layer.load_state_dict(wrong)
        assert layer.get_state_dict()["weights"].tolist() == given


def test_a_reset_forgets_the_spikes_and_keeps_the_weights(learning: ModuleType) -> None:
    """The answer after a reset finds no spike before it; without one it does."""
    spikes, silence = [True] * 3, [False] * 3
    with learning.RustWgpuRuleLayer(3, weight=0.25, param_a=0.1) as layer:
        layer.step(spikes, silence, dt=2.0)
        layer.reset()
        layer.step(silence, spikes, dt=2.0)
        assert layer.get_weights().tolist() == [0.25] * 3
        layer.step(spikes, silence, dt=2.0)
        layer.step(silence, spikes, dt=2.0)
        assert min(layer.get_weights()) > 0.25


@pytest.mark.parametrize(
    "wrong",
    [
        {"count": 0},
        {"rule_type": 9},
        {"weight": 1.1},
        {"param_a": -0.1},
        {"param_b": float("nan")},
        {"tau_e": 0.0},
        {"target_sum_weights": -1.0},
        {"tau_plus": 0.0},
        {"tau_minus": float("inf")},
    ],
)
def test_a_setting_outside_its_range_is_refused(
    learning: ModuleType, wrong: dict[str, float]
) -> None:
    """The refusal names the setting."""
    with pytest.raises(ValueError, match=next(iter(wrong))):
        learning.RustWgpuRuleLayer(**{"count": 3, **wrong})


@pytest.mark.parametrize(
    ("event", "match"),
    [
        (([True], [False] * 3, None), "pre_spikes must have length 3"),
        (([True] * 3, [False], None), "post_spikes must have length 3"),
        (([True] * 3, [False] * 3, [0.0]), "rewards must have length 3"),
        (([0.0, 1.1, 0.0], [False] * 3, None), "probabilities"),
        (([True] * 3, [False] * 3, [0.0, np.nan, 0.0]), "finite"),
        (([True] * 3, [False] * 3, None, 0.0), "dt"),
    ],
)
def test_a_wrong_step_is_refused(learning: ModuleType, event: tuple[Any, ...], match: str) -> None:
    """Vectors of another length and numbers without a meaning never reach the adapter."""
    with learning.RustWgpuRuleLayer(3) as layer:
        with pytest.raises(ValueError, match=match):
            layer.step(*event)
        with pytest.raises(ValueError, match="seed"):
            layer.step_analog([0.0] * 3, [0.0] * 3, [0.0] * 3, seed=-1)
        assert layer.get_weights().tolist() == [0.5] * 3


def test_a_layer_larger_than_a_binding_is_refused_with_both_numbers(
    learning: ModuleType,
) -> None:
    """One rule more than the adapter takes names what is needed and what there is."""
    offered = learning._lib.wgpu_storage_bytes()
    assert 0 < offered <= 1 << 30
    needed = offered // 4 * 4 + 4
    with pytest.raises(ValueError, match=f"bindings of {needed} bytes, .* takes {offered}$"):
        learning.RustWgpuRuleLayer(needed // 4)


def test_a_closed_layer_refuses_every_call(learning: ModuleType) -> None:
    """The library no longer holds the layer, so nothing answers for it."""
    layer = learning.RustWgpuRuleLayer(3)
    layer.close()
    layer.close()
    zeros = [0.0] * 3
    for call in (
        lambda: layer.step(zeros, zeros),
        lambda: layer.step_analog(zeros, zeros, zeros, seed=1),
        layer.get_weights,
        layer.get_state_dict,
        lambda: layer.load_state_dict({"weights": zeros}),
        layer.reset,
    ):
        with pytest.raises(RuntimeError, match="native learning handle is closed"):
            call()


def test_an_older_library_does_what_it_can(
    learning_with: Beside, learning_library: Path, tmp_path: Path
) -> None:
    """Without its three newer functions it starts at one half and cannot take weights."""
    newer = ("create_wgpu_layer_with_weight", "set_wgpu_weights", "wgpu_storage_bytes")
    bridge = learning_with(library_without(learning_library, tmp_path, *newer))
    with pytest.raises(RuntimeError, match="cannot set a WGPU initial weight"):
        bridge.RustWgpuRuleLayer(3, weight=0.2)
    with bridge.RustWgpuRuleLayer(3) as layer:
        assert layer.get_weights().tolist() == [0.5] * 3
        with pytest.raises(RuntimeError, match="lacks required symbol set_wgpu_weights"):
            layer.load_state_dict({"weights": [0.1, 0.2, 0.3]})


def test_weights_that_the_library_does_not_take_are_reported(
    learning_with: Beside, learning_library: Path, tmp_path: Path
) -> None:
    """A restored state is never taken for granted."""
    bridge = learning_with(faulty_library(learning_library, tmp_path, NO_WEIGHTS_TAKEN))
    refused = pytest.raises(RuntimeError, match="WGPU weight restoration failed")
    with bridge.RustWgpuRuleLayer(3) as layer, refused:
        layer.load_state_dict({"weights": [0.1, 0.2, 0.3]})


@pytest.mark.parametrize(
    ("status", "refusal", "match"),
    [
        (1, ValueError, "refused the arguments of {}"),
        (2, RuntimeError, "failed in {} or in an earlier call on the same object"),
        (3, RuntimeError, "the graphics adapter gave no weights for {}"),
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
    """No step, seed, reset or copy of the weights is taken for granted."""
    fault = f"#define STATUS {status}\n{STATUS_ONLY}"
    bridge = learning_with(faulty_library(learning_library, tmp_path, fault))
    zeros = [0.0] * 3
    with bridge.RustWgpuRuleLayer(3) as layer:
        for name, call in (
            ("step_wgpu_layer", lambda: layer.step(zeros, zeros)),
            ("set_wgpu_layer_seed", lambda: layer.step_analog(zeros, zeros, zeros, seed=1)),
            ("get_wgpu_weights", layer.get_weights),
            ("reset_wgpu_layer", layer.reset),
        ):
            with pytest.raises(refusal, match=match.format(name)):
                call()


def test_a_software_driver_is_taken_only_when_it_is_asked_for(learning_library: Path) -> None:
    """Without the variable, or without a driver, the refusal says what is missing."""
    drivers = sorted(Path("/usr/share/vulkan/icd.d").glob("lvp_icd*.json"))
    assert drivers, "the software Vulkan driver is needed: install mesa-vulkan-drivers"
    software = {**ONLY, "VK_DRIVER_FILES": str(drivers[0])}
    nothing = {**ONLY, "VK_DRIVER_FILES": "/nonexistent.json", SOFTWARE_VARIABLE: "1"}

    def found(environment: dict[str, str]) -> dict[str, Any]:
        library = {"SC_NEUROCORE_LIB_PATH": str(learning_library)}
        return run_in_installation(
            REPOSITORY / "src", ADAPTER, environment={**environment, **library}
        )

    taken = found({**software, SOFTWARE_VARIABLE: "1"})
    assert taken["answer"] == [0.25] * 3 and taken["offered"] > 0
    for environment in ({**software, SOFTWARE_VARIABLE: ""}, nothing):
        refused = found(environment)
        assert refused["offered"] == 0
        assert refused["answer"].startswith("WGPU initialisation failed; verify Vulkan")
        assert refused["answer"].endswith(f"only with {SOFTWARE_VARIABLE}=1")
