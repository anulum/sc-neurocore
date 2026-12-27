# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Deployment into a folder that holds files

"""``deploy`` does not replace a file that differs from the one it would write."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.cli_test_support import run_cli
from tests.nir_file_support import write_graph


def _contents(folder: Path) -> dict[str, bytes]:
    """Return the bytes of every file below a folder."""
    return {
        str(path.relative_to(folder)): path.read_bytes()
        for path in folder.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize("name", ["README.md", "project.tcl", "hdl/sc_lif_neuron.v"])
def test_a_file_of_ones_own_stops_the_deployment(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The file is named, nothing is written, and only ``--overwrite`` replaces it."""
    model = write_graph(tmp_path / "model.nir")
    folder = tmp_path / "work"
    own = folder / name
    own.parent.mkdir(parents=True)
    own.write_text("written by hand\n", encoding="utf-8")
    command = ("deploy", str(model), "--target", "artix7", "--output", str(folder))

    assert run_cli(*command) == 1
    assert _contents(folder) == {name: b"written by hand\n"}
    assert f"  {name}\n" in capsys.readouterr().out

    assert run_cli(*command, "--overwrite") == 0
    assert own.read_text(encoding="utf-8") != "written by hand\n"


def test_a_folder_in_the_place_of_a_file_stops_the_deployment(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A directory cannot be replaced by a file and is named as well."""
    model = write_graph(tmp_path / "model.nir")
    folder = tmp_path / "work"
    (folder / "README.md").mkdir(parents=True)

    assert run_cli("deploy", str(model), "--target", "zynq", "--output", str(folder)) == 1
    assert "  README.md\n" in capsys.readouterr().out
    assert _contents(folder) == {}


def test_the_same_deployment_can_be_repeated(tmp_path: Path) -> None:
    """Equal files are no obstacle, and modules added to ``hdl/`` stay."""
    model = write_graph(tmp_path / "model.nir")
    folder = tmp_path / "project"
    command = ("deploy", str(model), "--target", "artix7", "--output", str(folder))
    assert run_cli(*command) == 0
    (folder / "hdl" / "mine.v").write_text("module mine; endmodule\n", encoding="utf-8")
    former = _contents(folder)

    assert run_cli(*command) == 0
    assert _contents(folder) == former


def test_another_target_needs_another_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The files of one hardware family are not mixed with those of another."""
    model = write_graph(tmp_path / "model.nir")
    folder = tmp_path / "project"
    assert run_cli("deploy", str(model), "--target", "artix7", "--output", str(folder)) == 0
    former = _contents(folder)
    capsys.readouterr()

    assert run_cli("deploy", str(model), "--target", "zynq", "--output", str(folder)) == 1
    assert "  project.tcl\n  README.md\n" in capsys.readouterr().out
    assert _contents(folder) == former
