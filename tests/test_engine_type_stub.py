# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The type stub of the compiled engine module

"""Hold the engine's type stub to the names of the module that was built."""

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE = "sc_neurocore_engine.sc_neurocore_engine"
STUB = ROOT / "bridge/sc_neurocore_engine/sc_neurocore_engine.pyi"
#: Classes of the ``gpu`` feature, which the default build and its inventory leave out.
GPU_CLASSES = {"GpuDenseLayer", "GpuIzhikevichBatch", "GpuKuramoto", "GpuLifBatch"}


def _declared() -> dict[str, str]:
    """Return the public names of the stub with the kind the inventory uses for them."""
    kinds = {}
    for node in ast.parse(STUB.read_bytes()).body:
        if isinstance(node, ast.ClassDef):
            kinds[node.name] = "type"
        elif isinstance(node, ast.FunctionDef):
            kinds[node.name] = "builtin_function_or_method"
        elif isinstance(node, ast.AnnAssign):
            kinds[ast.unparse(node.target)] = ast.unparse(node.annotation)
    return {name: kind for name, kind in kinds.items() if name not in {"_Native", "_NativeType"}}


def test_the_stub_declares_what_the_built_module_exports() -> None:
    """A new, renamed or removed export needs its line in the stub, with the same kind."""
    inventory = json.loads((ROOT / "tests/fixtures/engine_abi_default.json").read_text("utf-8"))
    exported = {
        name: entry["kind"] for name, entry in inventory["inventory"]["modules"][MODULE].items()
    }
    assert _declared() == exported | dict.fromkeys(GPU_CLASSES, "type")


def test_the_package_imports_only_names_the_stub_declares() -> None:
    """The package catches ImportError, so a misspelt name would silently cost the fast path."""
    imported = {
        alias.name
        for path in (ROOT / "bridge/sc_neurocore_engine").glob("*.py")
        for node in ast.walk(ast.parse(path.read_bytes()))
        if isinstance(node, ast.ImportFrom)
        if node.module == MODULE or (node.level, node.module) == (1, "sc_neurocore_engine")
        for alias in node.names
    }
    assert imported - _declared().keys() == set()
    assert imported >= GPU_CLASSES
