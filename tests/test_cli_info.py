# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — cli info tests
"""``sc-neurocore info`` describes the installation that it runs in."""

from __future__ import annotations

import importlib.metadata
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore._version import VERSION
from tests.cli_test_support import run_cli
from tests.engine_requirement import require_engine
from tests.studio_reduced_interpreter import (
    PACKAGE_ROOT,
    reduced_interpreter,
    run_in_reduced_interpreter,
)

_ENGINE = "sc_neurocore_engine"
_BRIDGE = Path(__file__).resolve().parents[1] / "bridge"

#: Puts folders in front of the search path, imports modules and runs the command.
_INFO = """
import contextlib, importlib, io, json, sys
folders, modules = json.loads(sys.argv[1])
sys.path[:0] = folders
from sc_neurocore.cli import main
for module in modules:
    importlib.import_module(module)
text = io.StringIO()
with contextlib.redirect_stdout(text):
    status = main(["info"])
loaded = [name for name in ("numpy", "sc_neurocore.spike_codec") if name in sys.modules]
print(json.dumps({"status": status, "lines": text.getvalue().splitlines(), "loaded": loaded}))
"""


@pytest.fixture(scope="module")
def without_the_engine(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Give an interpreter of an installation without the Rust engine."""
    root = tmp_path_factory.mktemp("without-engine") / "environment"
    return reduced_interpreter(root, withheld=["sc-neurocore-engine"])


@pytest.fixture(scope="module")
def without_numpy(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Give an interpreter of an installation without NumPy and all that needs it."""
    root = tmp_path_factory.mktemp("without-numpy") / "environment"
    return reduced_interpreter(root, withheld=["numpy"])


def _info(python: Path, *folders: Path, modules: tuple[str, ...] = ()) -> dict[str, Any]:
    """Run the command in another interpreter, with more folders to import from."""
    request = json.dumps([[str(folder) for folder in folders], modules])
    answer = run_in_reduced_interpreter(python, _INFO, request)
    assert answer["status"] == 0
    return answer


def _engine_as_checked_in(folder: Path) -> None:
    """Copy the Python part of the engine; a checkout may also hold a library that was built."""
    built = shutil.ignore_patterns("*.so", "*.pyd", "__pycache__")
    shutil.copytree(_BRIDGE / _ENGINE, folder / _ENGINE, ignore=built)


def _engine_lines(answer: dict[str, Any]) -> tuple[str, str]:
    """Return what the report says of the engine and of its lane."""
    (engine,) = (line for line in answer["lines"] if line.startswith("Rust engine: "))
    (lane,) = (line for line in answer["lines"] if line.startswith("  rust "))
    return engine, lane.removeprefix("  rust (optional-package): ")


@pytest.mark.parametrize("command", [("info",), ("--version",)])
def test_the_command_reports_the_version_that_the_version_module_states(
    capsys: pytest.CaptureFixture[str], command: tuple[str, ...]
) -> None:
    """``info`` and ``--version`` print the one version that the root exports again."""
    import sc_neurocore

    assert sc_neurocore.__version__ is VERSION
    assert run_cli(*command) == 0
    assert f"sc-neurocore {VERSION}\n" in capsys.readouterr().out


def test_a_loaded_engine_is_named_with_its_version_and_its_instruction_set(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Both come from the engine itself."""
    engine = require_engine()
    assert run_cli("info") == 0
    text = capsys.readouterr().out
    assert f"Rust engine: {engine.__version__} ({engine.simd_tier()})" in text
    assert "rust (optional-package): present." in text


def test_a_package_of_another_release_names_the_difference(tmp_path: Path) -> None:
    """The package was replaced by another release and the engine was not."""
    engine = require_engine()
    package = tmp_path / "sc_neurocore"
    package.mkdir()
    for entry in (PACKAGE_ROOT / "sc_neurocore").iterdir():
        if entry.name not in {"_version.py", "__pycache__"}:
            (package / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    source = (PACKAGE_ROOT / "sc_neurocore" / "_version.py").read_text(encoding="utf-8")
    assert source.count(f'"{VERSION}"') == 1
    other = source.replace(f'"{VERSION}"', '"0.0.1"')
    (package / "_version.py").write_text(other, encoding="utf-8")
    answer = _info(Path(sys.executable), tmp_path)
    assert answer["lines"][0] == "sc-neurocore 0.0.1"
    found = f"{engine.__version__} ({engine.simd_tier()})"
    assert _engine_lines(answer)[0] == f"Rust engine: {found} [version mismatch: expected 0.0.1]"


def test_an_installation_without_the_engine_says_so(without_the_engine: Path) -> None:
    """The report names what to install."""
    engine, lane = _engine_lines(_info(without_the_engine))
    assert engine == "Rust engine: not available"
    assert lane.startswith("absent. The sc_neurocore_engine package is not installed. Install ")


def test_a_checkout_without_the_built_engine_has_no_engine(
    without_the_engine: Path, tmp_path: Path
) -> None:
    """The checkout holds the Python part of the engine; its library has to be built."""
    _engine_as_checked_in(tmp_path)
    engine, lane = _engine_lines(_info(without_the_engine, tmp_path))
    assert engine == "Rust engine: not available"
    assert lane.startswith("absent. The sc_neurocore_engine package is here without its compiled")


def test_an_engine_that_cannot_be_loaded_is_not_called_absent(
    without_the_engine: Path, tmp_path: Path
) -> None:
    """The library is there, and the loader of this host refuses it."""
    _engine_as_checked_in(tmp_path)
    (tmp_path / _ENGINE / f"{_ENGINE}.abi3.so").write_bytes(b"\x7fELF")
    engine, lane = _engine_lines(_info(without_the_engine, tmp_path))
    assert engine == "Rust engine: installed, but this Python cannot load it"
    assert lane == "present. The sc_neurocore_engine package is installed."


@pytest.mark.parametrize(
    "source",
    ['"""Another module of this name."""\n', "def simd_tier():\n    raise OSError\n"],
    ids=["nothing", "a probe that fails"],
)
def test_a_module_that_only_has_the_name_of_the_engine_is_named_as_unknown(
    source: str, without_the_engine: Path, tmp_path: Path
) -> None:
    """A file beside the script can hide the engine; the report shows that and goes on."""
    (tmp_path / f"{_ENGINE}.py").write_text(source, encoding="utf-8")
    engine, _ = _engine_lines(_info(without_the_engine, tmp_path))
    assert engine == f"Rust engine: unknown (unknown) [version mismatch: expected {VERSION}]"


def test_versions_of_installed_packages_are_read_without_an_import(
    without_the_engine: Path,
) -> None:
    """Only the engine imports NumPy; the report itself reads what is installed."""
    answer = _info(without_the_engine)
    expected = []
    for name, label in (("numpy", "NumPy"), ("jax", "JAX")):
        for distribution in importlib.metadata.distributions(name=name):
            expected.append(f"{label}: {distribution.version}")
            break
    assert [line for line in answer["lines"] if line.startswith(("NumPy: ", "JAX: "))] == expected
    assert expected
    assert answer["loaded"] == []


def test_a_loaded_package_states_its_own_version(capsys: pytest.CaptureFixture[str]) -> None:
    """A program that runs the command has NumPy in use."""
    import numpy

    assert run_cli("info") == 0
    assert f"NumPy: {numpy.__version__}\n" in capsys.readouterr().out


def test_an_installation_without_numpy_can_still_be_described(without_numpy: Path) -> None:
    """The report is most needed where a dependency is missing."""
    answer = _info(without_numpy)
    assert not any(line.startswith("NumPy") for line in answer["lines"])
    assert any(line.startswith("  python (bundled): present.") for line in answer["lines"])


def test_a_folder_that_only_has_the_name_of_numpy_states_no_version(
    without_numpy: Path, tmp_path: Path
) -> None:
    """Python imports an empty folder as a package without any content."""
    (tmp_path / "numpy").mkdir()
    answer = _info(without_numpy, tmp_path, modules=("numpy",))
    assert answer["loaded"] == ["numpy"]
    assert not any(line.startswith("NumPy") for line in answer["lines"])
