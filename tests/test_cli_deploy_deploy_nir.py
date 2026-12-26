# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — deploying a NIR model with the CLI

"""Tests of deploying a NIR model with the CLI."""

from __future__ import annotations

from pathlib import Path

import nir
import pytest

from sc_neurocore.nir_bridge.execution_metadata import write_execution_metadata
from tests.cli_test_support import run_cli
from tests.nir_file_support import population_graph, write_graph


def test_deploy_nir_writes_hardware_project(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A NIR graph traverses the public non-checkpoint deployment route."""
    model = write_graph(tmp_path / "model.nir")
    project = tmp_path / "project"
    assert run_cli("deploy", str(model), "--target", "artix7", "--output", str(project)) == 0
    assert (project / "project.tcl").is_file()
    assert "Loaded 5 nodes, timestep 1.0" in capsys.readouterr().out


def test_deploy_nir_takes_the_timestep_of_the_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without an option the stated step counts; another one contradicts the file."""
    graph = population_graph()
    graph.metadata = write_execution_metadata({}, dt=0.1, reset_mode="reset")
    model = tmp_path / "model.nir"
    nir.write(model, graph)
    command = ("deploy", str(model), "--target", "artix7", "--output", str(tmp_path / "project"))
    assert run_cli(*command) == 0
    assert "Loaded 5 nodes, timestep 0.1" in capsys.readouterr().out
    assert run_cli(*command, "--dt", "1") == 1
    assert (
        "Error: NIR import options conflict with recorded execution settings"
        in capsys.readouterr().out
    )


def test_deploy_nir_names_a_file_that_is_no_graph(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The answer is one sentence, and a file that is not there is called missing."""
    model = tmp_path / "model.nir"
    command = ("deploy", str(model), "--output", str(tmp_path / "project"))
    assert run_cli(*command) == 1
    assert capsys.readouterr().out.endswith(f"\n\nError: model file not found: {model}\n")
    model.write_bytes(b"no graph")
    assert run_cli(*command) == 1
    assert f"Error: {model} is not a NIR graph that can be read" in capsys.readouterr().out
