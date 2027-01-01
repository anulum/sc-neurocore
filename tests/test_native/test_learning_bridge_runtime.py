# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the learning runtime beside real, damaged and older libraries

"""What the learning runtime finds, takes and refuses when it is imported beside a library."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest
from learning_bridge_support import LIBRARY, STATUS_ONLY, faulty_library, library_without

from tests.studio_linked_installation import REPOSITORY, run_in_installation

Beside = Callable[[Path | None], ModuleType]

NAMED = """
import json, os, sys
from pathlib import Path
from sc_neurocore._native import learning_bridge as bridge
from sc_neurocore._native import learning_runtime as runtime
answer = {"available": bridge.is_available(), "path": runtime._lib and runtime._lib._name}
if bridge.is_available():
    with bridge.RustPlasticityRule(weight=0.25) as rule:
        answer["weight"] = rule.weight
print(json.dumps(answer))
"""


def test_the_library_beside_the_runtime_is_loaded(
    learning: ModuleType, learning_library: Path
) -> None:
    """The name that this platform gives a library leads to it, and a rule answers from there."""
    assert learning.is_available() is True
    loaded = Path(learning._lib._name)
    assert (loaded.name, loaded.resolve()) == (LIBRARY, learning_library.resolve())
    with learning.RustPlasticityRule(weight=0.25) as rule:
        assert rule.weight == 0.25


def test_a_library_named_in_the_environment_comes_first(
    learning_library: Path, tmp_path: Path
) -> None:
    """The variable names the file, and a name without a file leaves the runtime without one."""
    named = tmp_path / "elsewhere.so"
    named.symlink_to(learning_library)
    for path, expected in (
        (named, {"available": True, "path": str(named), "weight": 0.25}),
        (tmp_path / "missing.so", {"available": False, "path": None}),
    ):
        environment = {"SC_NEUROCORE_LIB_PATH": str(path)}
        assert run_in_installation(REPOSITORY / "src", NAMED, environment=environment) == expected


def test_every_owner_refuses_without_a_library(learning_with: Beside) -> None:
    """Nothing beside the runtime: it says so, and each constructor names the reason."""
    bridge = learning_with(None)
    assert bridge.is_available() is False
    assert bridge._HAS_LEARNING is False and bridge._lib is None
    for construct in (
        bridge.RustOnlineO1Synapse,
        bridge.RustPlasticityRule,
        bridge.RustEligentLearner,
        lambda: bridge.RustRuleLayer(3),
        lambda: bridge.RustWgpuRuleLayer(3),
    ):
        with pytest.raises(RuntimeError, match="libautonomous_learning is not available"):
            construct()
    with pytest.raises(RuntimeError, match="is not loaded; build crates/autonomous_learning"):
        bridge._get_lib()


def test_a_damaged_file_is_no_library(learning_with: Beside, tmp_path: Path) -> None:
    """The loader of the system refuses the file, and the runtime goes on without one."""
    damaged = tmp_path / "damaged.so"
    damaged.write_bytes(b"\x7fELF and nothing behind it")
    bridge = learning_with(damaged)
    assert bridge.is_available() is False and bridge._lib is None


def test_a_library_without_a_required_function_is_not_taken(
    learning_with: Beside, learning_library: Path, tmp_path: Path
) -> None:
    """One required function that is missing leaves no half of the library in use."""
    bridge = learning_with(library_without(learning_library, tmp_path, "create_rule"))
    assert bridge.is_available() is False and bridge._lib is None


@pytest.mark.parametrize(
    ("missing", "refused"),
    [
        ("create_online_o1_synapse", lambda bridge, layer: bridge.RustOnlineO1Synapse()),
        (
            "set_rule_layer_state_mem_checked",
            lambda bridge, layer: layer.load_state_dict(layer.get_state_dict()),
        ),
    ],
)
def test_an_older_library_lacks_only_its_newer_functions(
    learning_with: Beside,
    learning_library: Path,
    tmp_path: Path,
    missing: str,
    refused: Callable[[ModuleType, object], object],
) -> None:
    """The call that needs the function names it, and the rest works as before."""
    bridge = learning_with(library_without(learning_library, tmp_path, missing))
    assert bridge.is_available() is True
    with bridge.RustRuleLayer(3, weight=0.25) as layer:
        with pytest.raises(RuntimeError, match=f"lacks required symbol {missing}"):
            refused(bridge, layer)
        assert layer.get_weights().tolist() == [0.25] * 3


def test_a_library_that_answers_no_status_is_taken(
    learning_with: Beside, learning_library: Path, tmp_path: Path
) -> None:
    """Such a library leaves any number behind where a status would be, and nobody reads it."""
    older = faulty_library(
        library_without(learning_library, tmp_path, "learning_abi_version"),
        tmp_path,
        f"#define STATUS 7\n{STATUS_ONLY}",
    )
    bridge = learning_with(older)
    with bridge.RustPlasticityRule() as rule, bridge.RustRuleLayer(3, weight=0.25) as layer:
        rule.step(True, True)
        rule.reset()
        layer.step([True] * 3, [False] * 3, [0.0] * 3)
        assert layer.get_weights().tolist() == [0.25] * 3


def test_a_library_from_before_the_weighted_wgpu_layer_is_taken(
    learning_with: Beside, learning_library: Path, tmp_path: Path
) -> None:
    """Such a library cannot start a WGPU layer from a chosen weight and says so."""
    older = library_without(learning_library, tmp_path, "create_wgpu_layer_with_weight")
    bridge = learning_with(older)
    assert bridge.is_available() is True
    with pytest.raises(RuntimeError, match="cannot set a WGPU initial weight"):
        bridge.RustWgpuRuleLayer(3, weight=0.2)


def test_closing_never_raises(
    learning_with: Beside, learning_library: Path, tmp_path: Path
) -> None:
    """A library that cannot release a rule leaves it, as a finaliser has nobody to tell."""
    older = library_without(learning_library, tmp_path, "destroy_online_o1_synapse")
    synapse = learning_with(older).RustOnlineO1Synapse()
    synapse.close()
    with pytest.raises(RuntimeError, match="native learning handle is closed"):
        synapse.__enter__()


def test_the_shared_seed_is_set_checked_and_taken_back(learning: ModuleType) -> None:
    """A seed of 32 bits is kept until it is taken back; anything else changes nothing."""
    assert learning._DETERMINISTIC_SEED is None
    learning.set_deterministic_mode(42)
    for wrong, refusal in ((True, TypeError), (-1, ValueError), (1 << 32, ValueError)):
        with pytest.raises(refusal, match="seed"):
            learning.set_deterministic_mode(wrong)
    assert learning._DETERMINISTIC_SEED == 42
    learning.set_deterministic_mode()
    assert learning._DETERMINISTIC_SEED is None
