# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Vivado project of a deployment

"""The script that ``deploy`` writes for Vivado names files and devices that exist.

Vivado itself is not run here. What it needs from the script can be read from it:
the files, the device as Vivado spells it, and a place for its own project.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.cli_test_support import run_cli
from tests.nir_file_support import write_graph

_REPORT = Path(__file__).parents[1] / "hdl/reports/vivado_util_xc7z020_100mhz.rpt"


def _script(tmp_path: Path, target: str) -> list[str]:
    """Deploy a NIR graph and return the lines of ``project.tcl``."""
    model = write_graph(tmp_path / "model.nir")
    project = tmp_path / "project"
    assert run_cli("deploy", str(model), "--target", target, "--output", str(project)) == 0
    return (project / "project.tcl").read_text(encoding="utf-8").splitlines()


@pytest.mark.parametrize(
    ("target", "part"), [("artix7", "xc7a100tcsg324-1"), ("zynq", "xc7z020clg400-1")]
)
def test_the_script_opens_a_project_beside_itself(target: str, part: str, tmp_path: Path) -> None:
    """The README starts the script in its own folder, so no path may lead out of it."""
    script = _script(tmp_path, target)
    assert f"create_project sc_deploy vivado -part {part}" in script
    assert not [line for line in script if str(tmp_path) in line]


def test_the_zynq_device_is_spelled_as_vivado_reports_it(tmp_path: Path) -> None:
    """A report that Vivado wrote for the same device holds the same name."""
    part = _script(tmp_path, "zynq")[1].split()[-1]
    assert f"| Device       : {part}\n" in _REPORT.read_text(encoding="utf-8")


def test_every_file_of_the_script_exists(tmp_path: Path) -> None:
    """The one design file is there, and the script searches for no other."""
    script = _script(tmp_path, "artix7")
    added = [line.split()[1:] for line in script if line.startswith("add_files ")]
    assert added == [["sc_deploy_lif.sv"]]
    assert (tmp_path / "project" / "sc_deploy_lif.sv").is_file()
    assert "[glob" not in "\n".join(script)
