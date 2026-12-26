# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (deploy_web) from former test_cli_deploy.py

"""Tests of deploying a model for the web with the CLI."""

from __future__ import annotations

import json
from pathlib import Path

import nir
import pytest

from sc_neurocore.nir_bridge.execution_metadata import write_execution_metadata
from tests.cli_test_support import run_cli
from tests.nir_file_support import population_graph


@pytest.mark.parametrize(
    ("stated", "options", "expected"),
    [(0.1, (), 0.1), (None, (), 1.0), (None, ("--dt", "0.5"), 0.5)],
    ids=["stated", "nowhere", "given"],
)
def test_deploy_web_states_the_timestep_of_a_nir_file(
    stated: float | None,
    options: tuple[str, ...],
    expected: float,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The browser project holds the model, and its manifest the step of the model."""
    graph = population_graph()
    if stated is not None:
        graph.metadata = write_execution_metadata({}, dt=stated, reset_mode="reset")
    model, web = tmp_path / "model.nir", tmp_path / "web"
    nir.write(model, graph)
    assert run_cli("deploy", str(model), "--target", "web", "--output", str(web), *options) == 0
    manifest = json.loads((web / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dt"] == expected
    assert (web / manifest["artefacts"]["model"]).read_bytes() == model.read_bytes()
    output = capsys.readouterr().out
    assert str(web / "manifest.json") in output
    assert str(web / "index.html") in output


def test_deploy_web_copies_a_checkpoint_with_the_default_step(tmp_path: Path) -> None:
    """A checkpoint states no step and is copied unread."""
    model, web = tmp_path / "model.pt", tmp_path / "web"
    model.write_bytes(b"weights")
    assert run_cli("deploy", str(model), "--target", "web", "--output", str(web)) == 0
    assert json.loads((web / "manifest.json").read_text(encoding="utf-8"))["dt"] == 1.0


def test_deploy_web_refuses_a_model_that_is_not_there(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The refusal of the browser deployment gives status one."""
    model = tmp_path / "model.pt"
    assert run_cli("deploy", str(model), "--target", "web", "--output", str(tmp_path / "web")) == 1
    assert f"Error: model file not found: {model}" in capsys.readouterr().out
