# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — tests of the browser target of the deploy command

"""``sc-neurocore deploy --target web`` writes a page and a manifest that a browser can read."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import nir
import numpy as np
import pytest

from sc_neurocore.nir_bridge.execution_metadata import write_execution_metadata
from tests.cli_test_support import run_cli
from tests.nir_file_support import population_graph


@pytest.fixture
def model(tmp_path: Path) -> Path:
    """Write a NIR graph of one leaky layer."""
    path = tmp_path / "leaky.nir"
    one = np.ones(2)
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([2])}),
            "leaky": nir.LIF(tau=one * 10.0, r=one, v_leak=one * 0.0, v_threshold=one),
            "output": nir.Output(output_type={"output": np.array([2])}),
        },
        edges=[("input", "leaky"), ("leaky", "output")],
    )
    nir.write(path, graph)
    return path


def _refuse(name: str) -> Any:
    """Refuse the names of JavaScript that JSON does not hold, as a browser does."""
    raise AssertionError(f"{name} is not JSON")


def test_the_command_writes_the_page_and_the_manifest_that_it_names(
    model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Both printed paths exist, and the manifest names every other file."""
    output = tmp_path / "web"
    status = run_cli("deploy", str(model), "--target", "web", "--output", str(output), "--T", "64")
    text = capsys.readouterr().out
    assert status == 0, text
    assert f"  Manifest: {output / 'manifest.json'}\n" in text
    assert f"  Entry:    {output / 'index.html'}\n" in text
    manifest = json.loads((output / "manifest.json").read_text("utf-8"), parse_constant=_refuse)
    assert (manifest["model_name"], manifest["bitstream_length"]) == ("leaky.nir", 64)
    files = {str(path.relative_to(output)) for path in output.rglob("*") if path.is_file()}
    assert files == set(manifest["artefacts"].values())
    assert (output / "model" / "leaky.nir").read_bytes() == model.read_bytes()


def test_a_bundle_is_renewed_from_the_model_that_it_holds(
    model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Whoever kept only the bundle can change its settings."""
    output = tmp_path / "web"
    options = ("--target", "web", "--output", str(output))
    assert run_cli("deploy", str(model), *options) == 0
    held = output / "model" / "leaky.nir"
    assert run_cli("deploy", str(held), *options, "--T", "64") == 0, capsys.readouterr().out
    assert held.read_bytes() == model.read_bytes()
    assert json.loads((output / "manifest.json").read_text("utf-8"))["bitstream_length"] == 64


@pytest.mark.parametrize("step", ["nan", "inf", "0", "-1"])
@pytest.mark.parametrize("suffix", [".nir", ".pt"])
def test_a_time_step_that_is_no_positive_number_is_refused(
    suffix: str, step: str, model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The browser could not read a manifest with it, so none is written."""
    if suffix == ".pt":
        model = tmp_path / "weights.pt"
        model.write_bytes(b"weights")
    output = tmp_path / "web"
    status = run_cli(
        "deploy", str(model), "--target", "web", "--output", str(output), f"--dt={step}"
    )
    assert status == 1
    assert "dt must be " in capsys.readouterr().out.splitlines()[-1]
    assert list(output.iterdir()) == []


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("weights.pkl", "unsupported web model format '.pkl'. Supported: .json, .nir, .pt, .pth"),
        ("absent.nir", "model file not found: "),
    ],
)
def test_a_file_that_is_no_model_is_refused(
    name: str, reason: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command says which file it could not take and ends with one."""
    (tmp_path / "weights.pkl").write_bytes(b"\x80\x04N.")
    output = tmp_path / "web"
    given = ("deploy", str(tmp_path / name), "--target", "web", "--output", str(output))
    assert run_cli(*given) == 1
    assert f"Error: {reason}" in capsys.readouterr().out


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
