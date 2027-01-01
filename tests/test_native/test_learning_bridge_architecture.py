# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Learning-bridge architecture tests

"""Facade identity, optional-dependency, and anti-GodFile contracts."""

from __future__ import annotations

import ast
from configparser import ConfigParser
from pathlib import Path
from types import ModuleType

import pytest

from sc_neurocore._native import learning_bridge as bridge
from sc_neurocore._native import learning_runtime
from tests.studio_linked_installation import REPOSITORY, run_in_installation
from tests.studio_reduced_interpreter import reduced_interpreter
from tools.focused_coverage import read_table


def test_facade_preserves_historical_public_identity() -> None:
    """The facade keeps the historical public names as the same objects."""
    public_types = [
        bridge.OnlineO1SnapshotFFI,
        bridge.RustOnlineO1Synapse,
        bridge.RustPlasticityRule,
        bridge.RustEligentLearner,
        bridge.RustRuleLayer,
        bridge.RustWgpuRuleLayer,
    ]
    if hasattr(bridge, "TorchRuleLayer"):
        public_types.extend((bridge.TorchRuleLayer, bridge.AutogradSTDPLayer))
        assert bridge.AutogradSTDPLayer is bridge.TorchRuleLayer
    assert all(item.__module__ == bridge.__name__ for item in public_types)
    assert bridge.create_plasticity_layer.__module__ == bridge.__name__
    assert len(bridge.__all__) == len(set(bridge.__all__))


def test_facade_runtime_diagnostics_are_read_only_views(learning: ModuleType) -> None:
    """The facade shows what its runtime holds at this moment and no other name."""
    assert learning.is_available() is learning._HAS_LEARNING is True
    assert learning._lib is learning._get_lib()
    learning.set_deterministic_mode(12)
    assert learning._DETERMINISTIC_SEED == 12
    with pytest.raises(AttributeError, match="no attribute 'not_a_real_attribute'"):
        learning.not_a_real_attribute


def test_factory_selects_all_backends(learning: ModuleType) -> None:
    """The factory builds each backend by its name in any spelling of the letters."""
    with learning.create_plasticity_layer(3, backend="RuSt", weight=0.25) as rust:
        assert isinstance(rust, learning.RustRuleLayer)
        assert rust.get_weights().tolist() == [0.25] * 3
    layer = learning.create_plasticity_layer(3, backend="torch", autograd=False)
    assert isinstance(layer, learning.TorchRuleLayer)
    # Only the WGPU layer asks for a graphics adapter; a host without one is told so by name.
    try:
        with learning.create_plasticity_layer(3, backend="RUST-WGPU") as wgpu:
            assert isinstance(wgpu, learning.RustWgpuRuleLayer)
    except RuntimeError as refusal:
        assert str(refusal).startswith("WGPU initialisation failed; verify Vulkan")


def test_factory_rejects_invalid_backend(learning: ModuleType) -> None:
    """The factory refuses an unknown backend name."""
    with pytest.raises(TypeError, match="string"):
        learning.create_plasticity_layer(3, backend=1)
    with pytest.raises(ValueError, match="expected"):
        learning.create_plasticity_layer(3, backend="unknown")


WITHOUT_TORCH = """
import json
from sc_neurocore._native import learning_bridge as bridge
try:
    bridge.create_plasticity_layer(3, backend="torch")
except ImportError as error:
    refusal = str(error)
with bridge.create_plasticity_layer(3, backend="rust", weight=0.25) as layer:
    weights = layer.get_weights().tolist()
print(json.dumps({"names": sorted(bridge.__all__), "refusal": refusal, "weights": weights}))
"""


def test_the_bridge_works_where_torch_is_not_installed(
    tmp_path: Path, learning_library: Path
) -> None:
    """Without the package Torch its two names are gone, its backend says why, and Rust works."""
    assert learning_library.is_file()
    interpreter = reduced_interpreter(tmp_path / "environment", withheld=["torch"])
    answer = run_in_installation(REPOSITORY / "src", WITHOUT_TORCH, interpreter=interpreter)
    assert set(bridge.__all__) - set(answer["names"]) == {"TorchRuleLayer", "AutogradSTDPLayer"}
    assert "the Torch learning backend requires the 'torch' extra" in answer["refusal"]
    assert answer["weights"] == [0.25] * 3


# The concern of each divided module, as the top-level classes and functions it owns.
# A new definition is placed by deciding which concern it belongs to, then listing it here.
_OWNED_DEFINITIONS: dict[str, frozenset[str]] = {
    "learning_factory.py": frozenset(
        {
            "create_plasticity_layer",
        }
    ),
    "learning_runtime.py": frozenset(
        {
            "OnlineO1SnapshotFFI",
            "_library_path",
            "_bind_optional",
            "_status_type",
            "_bind_rule_api",
            "_bind_learner_api",
            "_bind_layer_api",
            "_bind_wgpu_api",
            "_bind_online_o1_api",
            "_load_native_library",
            "_get_lib",
            "is_available",
            "has_symbol",
            "require_symbol",
            "failure",
            "destroy_noexcept",
            "set_deterministic_mode",
            "deterministic_seed",
        }
    ),
    "learning_rust.py": frozenset(
        {
            "_require_native",
            "_NativeOwner",
            "RustOnlineO1Synapse",
            "RustPlasticityRule",
            "RustEligentLearner",
        }
    ),
    "learning_rust_layer.py": frozenset(
        {
            "_validated_state",
            "RustRuleLayer",
        }
    ),
    "learning_torch.py": frozenset(
        {
            "TorchRuleLayer",
        }
    ),
    "learning_torch_autograd.py": frozenset(
        {
            "_BiologicalAutogradFactory",
        }
    ),
    "learning_torch_precision.py": frozenset(
        {
            "normalise_bit_spec",
            "normalise_clip",
            "quantise_tensor",
        }
    ),
    "learning_torch_support.py": frozenset(
        {
            "rule_parameters",
            "validate_input",
        }
    ),
    "learning_validation.py": frozenset(
        {
            "require_integral",
            "require_non_negative_integral",
            "require_integral_range",
            "require_count",
            "require_rule_type",
            "require_bool",
            "require_finite_float",
            "require_positive_float",
            "require_non_negative_float",
            "require_unit_interval",
            "require_u32_seed",
            "require_u64_seed",
            "saturate",
            "_require_vector",
            "as_bool_vector",
            "as_float_vector",
            "as_probability_vector",
        }
    ),
    "learning_wgpu.py": frozenset(
        {
            "RustWgpuRuleLayer",
        }
    ),
}

# The facade re-exports the divided modules and delegates; these are all it defines.
_FACADE_DEFINITIONS = frozenset({"is_available", "set_deterministic_mode", "__getattr__"})


def _top_level_definitions(path: Path) -> set[str]:
    """Return the names of the top-level classes and functions a module defines."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    kinds = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    return {node.name for node in tree.body if isinstance(node, kinds)}


def test_each_divided_module_owns_its_declared_concern_and_is_licensed() -> None:
    """Each divided module defines exactly its declared names, none twice, under the licence header."""
    native_dir = Path(bridge.__file__).parent
    paths = {path.name: path for path in native_dir.glob("learning_*.py")}
    assert set(paths) == set(_OWNED_DEFINITIONS) | {"learning_bridge.py"}
    owner: dict[str, str] = {}
    for name, declared in _OWNED_DEFINITIONS.items():
        assert _top_level_definitions(paths[name]) == declared, name
        for definition in declared:
            assert definition not in owner, (
                f"{definition} is defined in {owner.get(definition)} and {name}"
            )
            owner[definition] = name
        lines = paths[name].read_text(encoding="utf-8").splitlines()
        assert lines[0] == "# SPDX-License-Identifier: AGPL-3.0-or-later"
        assert any('"""' in line for line in lines[:20])


def test_facade_only_re_exports_and_delegates() -> None:
    """The facade defines no class and only its delegating functions; everything else is re-exported."""
    assert _top_level_definitions(Path(bridge.__file__)) == _FACADE_DEFINITIONS


def test_facade_private_loader_aliases_runtime() -> None:
    """The facade's private loader is the runtime's own loader."""
    assert bridge._get_lib is learning_runtime._get_lib
    assert bridge._load_native_library is learning_runtime._load_native_library


def test_ci_enforces_exact_learning_bridge_coverage() -> None:
    """The hosted run keeps every statement and branch of the bridge measured, children included."""
    (gate,) = (gate for gate in read_table() if gate.name == "Autonomous-learning bridge")
    assert gate.settings == "tests/learning_bridge.coveragerc"
    assert gate.tests == ("tests/test_native/test_learning_bridge_*.py",)
    settings = ConfigParser()
    settings.read(REPOSITORY / "tests" / "learning_bridge.coveragerc")
    assert settings["run"]["patch"] == "subprocess"
    assert settings["run"]["include"] == "*/src/sc_neurocore/_native/learning*.py"
    assert settings.getboolean("run", "branch") is True
    assert (settings["report"]["fail_under"], settings["report"]["exclude_lines"]) == ("100", "")
