# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Verilog library of a deployment

"""``deploy`` puts the Verilog modules of the package beside the project."""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_neurocore.hdl.resources import baseline_primitive_text, list_baseline_primitive_rtl
from tests.cli_test_support import run_cli
from tests.nir_file_support import write_graph
from tests.tool_path_support import only_tools


@pytest.mark.parametrize("target", ["ice40", "ecp5", "artix7", "zynq"])
def test_the_library_lies_in_hdl(
    target: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every module lies in ``hdl/`` itself, and iCE40 gets its own dense layer."""
    model = write_graph(tmp_path / "model.nir")
    project = tmp_path / "project"
    with only_tools(tmp_path / "tools"):
        assert run_cli("deploy", str(model), "--target", target, "--output", str(project)) == 0

    names = list_baseline_primitive_rtl()
    assert sorted(path.name for path in (project / "hdl").iterdir()) == sorted(names)
    for name in names:
        expected = baseline_primitive_text(name, ice40=target == "ice40")
        assert (project / "hdl" / name).read_text(encoding="utf-8") == expected
    assert f"Copied {len(names)} Verilog modules" in capsys.readouterr().out


def test_a_second_deployment_renews_the_library(tmp_path: Path) -> None:
    """A module left by an earlier version is gone after the next deployment."""
    model = write_graph(tmp_path / "model.nir")
    project = tmp_path / "project"
    stale = project / "hdl" / "stale.v"
    stale.parent.mkdir(parents=True)
    stale.write_text("stale", encoding="utf-8")

    assert run_cli("deploy", str(model), "--target", "artix7", "--output", str(project)) == 0
    assert not stale.exists()
