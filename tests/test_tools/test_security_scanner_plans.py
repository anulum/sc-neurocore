# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the two plans of the security scanners

"""Which security scanners can run on a host, asked with the manifest of the repository.

Both plans run as programs of their own on hosts laid out by the test: an interpreter with an
empty folder around it, and one with programs beside it or on ``PATH``. The programs leave a mark
when they are started; a plan starts none.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import packaging
import pytest

from tools.host_limits import time_limit
from tools.security_scan import python_code_scanner_plan, rust_supply_chain_scanner_plan
from tools.security_scanner_manifest import build_scanner_manifest

ROOT = Path(__file__).resolve().parents[2]
PLANS = {
    "python_code_scanner_plan": {"bandit", "mypy", "pip-audit", "pyright", "ruff", "semgrep"},
    "rust_supply_chain_scanner_plan": {
        "actionlint",
        "cargo-audit",
        "cargo-deny",
        "cargo-fuzz-nightly",
        "osv-scanner",
        "reuse",
        "syft-cyclonedx",
        "trivy fs",
    },
}
HEAVY = {"cargo-fuzz-nightly", "trivy fs"}


def host(folder: Path, *beside: str, on_path: tuple[str, ...] = ()) -> Path:
    """Lay out an interpreter with programs beside it and others on ``PATH``.

    The profiles of the dependency audit read requirements, so ``packaging`` is the one module
    that the interpreter has besides its own.
    """
    for name, programs in (("python", beside), ("path", on_path)):
        (folder / name).mkdir(parents=True)
        for program in programs:
            file = folder / name / program
            file.write_text(f"#!/bin/sh\n: > '{folder}/started'\n", encoding="utf-8")
            file.chmod(0o755)
    (folder / "python/python").symlink_to(Path(sys.executable).resolve())
    (folder / "modules").mkdir()
    (folder / "modules/packaging").symlink_to(Path(packaging.__file__).parent)
    return folder


def surroundings(folder: Path) -> dict[str, str]:
    """Return the whole environment of a program on a laid-out host."""
    return {"PATH": str(folder / "path"), "PYTHONPATH": str(folder / "modules")}


def plan(
    folder: Path, name: str, *options: str, root: Path = ROOT
) -> tuple[int, dict[str, dict[str, Any]]]:
    """Run a plan on a host; return its exit status and its scanners by name."""
    ran = subprocess.run(
        [str(folder / "python/python"), "-B", f"{root}/tools/security_scan/{name}.py", *options],
        capture_output=True,
        text=True,
        env=surroundings(folder),
        timeout=time_limit(120),
        check=False,
    )
    assert ran.stderr == ""
    answer = json.loads(ran.stdout)
    assert answer["scanner_count"] == len(answer["scanners"])
    names = [scanner["name"] for scanner in answer["scanners"]]
    assert names == sorted(names)
    assert not (folder / "started").exists()
    return ran.returncode, {scanner["name"]: scanner for scanner in answer["scanners"]}


@pytest.mark.parametrize("name", PLANS)
def test_a_host_without_scanners_has_none_available(tmp_path: Path, name: str) -> None:
    """Python and Cargo start most of the scanners, and neither of them is one."""
    bare = host(tmp_path / "bare", on_path=("cargo", "python"))
    status, scanners = plan(bare, name, "--fail-on-missing-required-inputs")
    assert status == 0
    assert scanners.keys() == PLANS[name]
    programs = {entry["name"]: entry["program"] for entry in build_scanner_manifest()["scanners"]}
    for scanner, entry in scanners.items():
        assert entry == {
            "name": scanner,
            "run_class": "deferred_heavy" if scanner in HEAVY else "missing_tool",
            "executable": programs[scanner],
            "missing_required_inputs": [],
        }


def test_a_program_beside_the_interpreter_or_on_the_path_is_available(tmp_path: Path) -> None:
    """A runner finds its scanner in both places."""
    some = host(tmp_path / "some", "mypy", "reuse", on_path=("semgrep", "cargo-deny", "trivy"))
    _, python = plan(some, "python_code_scanner_plan")
    assert {name for name, entry in python.items() if entry["run_class"] == "available"} == {
        "mypy",
        "semgrep",
    }
    _, rust = plan(some, "rust_supply_chain_scanner_plan", "--include-heavy")
    assert {name for name, entry in rust.items() if entry["run_class"] == "available"} == {
        "cargo-deny",
        "reuse",
        "trivy fs",
    }
    assert rust["cargo-fuzz-nightly"]["run_class"] == "missing_tool"


@pytest.mark.parametrize("name", PLANS)
def test_a_tree_without_the_inputs_fails_only_on_request(tmp_path: Path, name: str) -> None:
    """The plan of a tree that holds the tools alone names each input that a scanner needs."""
    root = tmp_path / "tree"
    shutil.copytree(ROOT / "tools", root / "tools", ignore=shutil.ignore_patterns("__pycache__"))
    bare = host(tmp_path / "bare")
    assert plan(bare, name, root=root)[0] == 0
    status, scanners = plan(bare, name, "--fail-on-missing-required-inputs", root=root)
    assert status == 1
    for entry in build_scanner_manifest()["scanners"]:
        if entry["name"] in PLANS[name] - HEAVY:
            needed = {source["path"] for source in entry["inputs"] if source["required"]}
            missing = sorted(path for path in needed if not (root / path).exists())
            assert scanners[entry["name"]]["missing_required_inputs"] == missing
            assert missing and scanners[entry["name"]]["run_class"] == "missing_required_input"


@pytest.mark.parametrize("name", PLANS)
def test_the_plan_is_written_where_it_is_asked_for(tmp_path: Path, name: str) -> None:
    """The file holds what the program prints without the option."""
    bare = host(tmp_path / "bare")
    command = [str(bare / "python/python"), "-B", f"{ROOT}/tools/security_scan/{name}.py"]
    printed = subprocess.run(command, capture_output=True, env=surroundings(bare), check=True)
    written = tmp_path / "plan.json"
    subprocess.run([*command, "--output", str(written)], env=surroundings(bare), check=True)
    assert written.read_bytes() == printed.stdout


def test_a_manifest_without_a_scanner_is_refused(tmp_path: Path) -> None:
    """A scanner that the manifest lost is no scanner without inputs."""
    manifest = build_scanner_manifest()
    manifest["scanners"] = [
        entry for entry in manifest["scanners"] if entry["name"] not in {"bandit", "reuse"}
    ]
    with pytest.raises(ValueError, match="^The scanner manifest does not name bandit$"):
        python_code_scanner_plan.build_scanner_plan(repo_root=tmp_path, manifest_payload=manifest)
    with pytest.raises(ValueError, match="^The scanner manifest does not name reuse$"):
        rust_supply_chain_scanner_plan.build_rust_supply_chain_plan(
            manifest, repo_root=tmp_path, include_heavy=False
        )


@pytest.mark.parametrize("module", [python_code_scanner_plan, rust_supply_chain_scanner_plan])
def test_the_plan_of_this_host_follows_its_programs(
    module: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The interpreter of the tests has its own neighbours; the checkout has every input."""
    written = tmp_path / "plan.json"
    assert module.main(["--fail-on-missing-required-inputs"]) == 0
    assert module.main(["--output", str(written)]) == 0
    text = capsys.readouterr().out
    assert written.read_text(encoding="utf-8") == text
    beside = Path(sys.executable).parent
    for entry in json.loads(text)["scanners"]:
        found = shutil.which(entry["executable"]) or (beside / entry["executable"]).is_file()
        if entry["name"] not in HEAVY:
            assert entry["run_class"] == ("available" if found else "missing_tool")


def test_the_plans_together_cover_the_scanners_of_other_programs() -> None:
    """Each scanner of the manifest with a program of its own stands in one plan, or runs alone."""
    programs = {
        entry["name"]
        for entry in build_scanner_manifest()["scanners"]
        if entry["program"] != "python"
    }
    planned = set.union(*PLANS.values())
    assert programs - planned == {"gitleaks"}
    assert planned <= programs
