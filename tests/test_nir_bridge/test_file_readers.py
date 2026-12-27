# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — every reader of a NIR file checks it first

"""Give one NIR file to each command and function that opens such files."""

from __future__ import annotations

import ast
from contextlib import chdir
from pathlib import Path

import pytest

import sc_neurocore
from sc_neurocore.ir.scnir_convert import SCNIRConversionConfig, export_scnir_from_nir
from sc_neurocore.nir_bridge.file_admission import read_nir_graph
from sc_neurocore.nir_bridge.refusals import NirRefusal
from tests import nir_file_support as files
from tests.cli_test_support import run_cli
from tests.shipped_modules_support import shipped_module_paths

COMMANDS = {
    "compile-nir": ("compile-nir", "model.nir", "--output", "built"),
    "deploy": ("deploy", "model.nir", "--target", "artix7", "--output", "built"),
    "map-nir": ("map-nir", "model.nir", "--output", "built"),
    "scnir": ("scnir", "export", "model.nir", "--output", "model.scnir.json"),
}


def _files(folder: Path) -> set[Path]:
    """Return every file below a folder."""
    return {path for path in folder.rglob("*") if path.is_file()}


@pytest.mark.parametrize("name", COMMANDS)
def test_a_command_refuses_a_graph_with_values_of_another_file(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command ends before it writes anything; serve has its test beside the server."""
    files.changed_graph(tmp_path / "model.nir", files.external_link)
    before = _files(tmp_path)
    try:
        with chdir(tmp_path):
            assert run_cli(*COMMANDS[name]) == 1
        answer = capsys.readouterr().out
    except NirRefusal as refusal:
        answer = str(refusal)
    assert "'/node/nodes/w' in this NIR file holds the link 'weight'" in answer
    assert _files(tmp_path) == before


@pytest.mark.parametrize("name", COMMANDS)
def test_a_command_takes_the_same_graph_with_its_own_values(name: str, tmp_path: Path) -> None:
    """The check refuses no file as NIR writes it."""
    model = files.write_graph(tmp_path / "model.nir")
    with chdir(tmp_path):
        assert run_cli(*COMMANDS[name]) == 0
    assert _files(tmp_path) > {model}


def test_the_scnir_export_is_refused_in_python_as_well(tmp_path: Path) -> None:
    """The function has callers besides the command."""
    model = files.changed_graph(tmp_path / "model.nir", files.external_link)
    output = tmp_path / "model.scnir.json"
    config = SCNIRConversionConfig(bitstream_length=256)
    with pytest.raises(NirRefusal, match="holds the link 'weight'"):
        export_scnir_from_nir(model, output_path=output, config=config)
    assert not output.exists()


def test_a_checked_graph_is_the_graph_of_the_file(tmp_path: Path) -> None:
    """The reader passes the caller's limit on and returns what NIR reads."""
    model = files.write_graph(tmp_path / "model.nir")
    assert set(read_nir_graph(model).nodes) == set(files.population_graph().nodes)
    with pytest.raises(NirRefusal, match="above the limit of 1$"):
        read_nir_graph(model, max_bytes=1)


def _reads_nir(source: str) -> bool:
    """Return whether a module reads a NIR file with the package itself."""
    tree = ast.parse(source)
    names = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
        if alias.name == "nir"
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "nir":
            if any(alias.name in {"read", "*"} for alias in node.names):
                return True
        if isinstance(node, ast.Attribute) and node.attr == "read":
            if isinstance(node.value, ast.Name) and node.value.id in names | {"nir", "nir_lib"}:
                return True
    return False


def test_no_other_module_reads_a_nir_file() -> None:
    """A second reader would go past the check."""
    root = Path(sc_neurocore.__file__).parent
    readers = [
        path.relative_to(root).as_posix()
        for path in shipped_module_paths(root.parent)
        if "nir" in (source := path.read_text(encoding="utf-8")) and _reads_nir(source)
    ]
    assert readers == ["nir_bridge/file_admission.py"]
