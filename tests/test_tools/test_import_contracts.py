# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The import contracts cover the whole package and run at commit and in CI

"""Hold the import contracts of ``pyproject.toml`` to the package, the hook and the CI step.

import-linter itself checks the imports. These tests check what it cannot: that the layers are the
ones the package has, that no contract was switched off, and that the hook and CI run one version.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _config() -> dict[str, object]:
    """Return the ``[tool.importlinter]`` table.

    Returns
    -------
    dict of str to object
        import-linter's configuration.
    """
    tool = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]
    assert isinstance(tool, dict)
    config = tool["importlinter"]
    assert isinstance(config, dict)
    return config


def _contracts() -> dict[str, dict[str, object]]:
    """Return the contracts by their identifier.

    Returns
    -------
    dict of str to dict
        Each contract's settings.
    """
    contracts = _config()["contracts"]
    assert isinstance(contracts, list)
    return {contract["id"]: contract for contract in contracts}


def test_the_layers_hold_every_part_of_the_package_once() -> None:
    """Each package and module of ``sc_neurocore`` has one place, and no layer names another."""
    contract = _contracts()["layers"]
    assert (contract["type"], contract["exhaustive"]) == ("layers", True)
    layers = contract["layers"]
    assert isinstance(layers, list)
    placed = [name for layer in layers for name in re.split(r"\s*:\s*", layer.strip())]
    source = ROOT / "src/sc_neurocore"
    parts = {path.stem for path in source.glob("*.py") if path.name != "__init__.py"}
    parts |= {path.parent.name for path in source.glob("*/__init__.py")}
    assert len(placed) == len(set(placed))
    assert set(placed) == parts


def test_an_entry_that_matches_no_import_still_fails() -> None:
    """The exceptions are sorted, unique, and an outdated one is an error and no warning."""
    for contract in _contracts().values():
        assert "unmatched_ignored_imports_alerting" not in contract
    ignored = _contracts()["layers"]["ignored_imports"]
    assert isinstance(ignored, list)
    assert ignored == sorted(set(ignored))
    assert not any("*" in entry for entry in ignored)


def test_the_hook_and_ci_run_the_same_locked_version() -> None:
    """The commit hook and the lint job run the contracts with the version of the lock."""
    source = (ROOT / "requirements/import-linter.in").read_text(encoding="utf-8")
    pinned = re.search(r"^import-linter==\S+$", source, re.MULTILINE)
    assert pinned is not None
    lock = (ROOT / "requirements/import-linter.txt").read_text(encoding="utf-8")
    assert f"{pinned[0]} \\\n    --hash=sha256:" in lock
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    hooks = {hook["id"]: hook for repository in config["repos"] for hook in repository["hooks"]}
    assert hooks["import-contracts"]["additional_dependencies"] == [pinned[0]]
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    runs = "\n".join(str(step.get("run", "")) for step in workflow["jobs"]["lint"]["steps"])
    assert "install --require-hashes -r requirements/import-linter.txt" in runs
    assert 'PYTHONPATH=src "$RUNNER_TEMP/import-linter/bin/lint-imports" --no-cache' in runs
