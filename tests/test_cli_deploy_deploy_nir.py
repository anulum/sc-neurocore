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

import pytest

from tests.cli_test_support import run_cli
from tests.nir_file_support import write_graph


def test_deploy_nir_writes_hardware_project(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A NIR graph traverses the public non-checkpoint deployment route."""
    model = write_graph(tmp_path / "model.nir")
    project = tmp_path / "project"
    assert run_cli("deploy", str(model), "--target", "artix7", "--output", str(project)) == 0
    assert (project / "project.tcl").is_file()
    assert "Loaded 5 nodes" in capsys.readouterr().out
