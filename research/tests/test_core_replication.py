# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the copy of the library with a start script

"""The copy of the library runs by itself, and no copy overwrites anything."""

from __future__ import annotations

import subprocess
import sys
from contextlib import chdir
from pathlib import Path

import pytest

import sc_neurocore
from speculative.core_replication import VonNeumannProbe
from tools.host_limits import time_limit


def test_the_copy_runs_by_itself(tmp_path: Path) -> None:
    """The script in the copy imports the copied library and starts the next probe."""
    with chdir(tmp_path):
        VonNeumannProbe(probe_id=1).replicate("colony")
    colony = tmp_path / "colony"
    run = subprocess.run(
        [sys.executable, str(colony / "launch_probe.py")],
        cwd=tmp_path,
        env={"PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=True,
        timeout=time_limit(600),
    )
    assert run.stdout.splitlines()[-1] == f"Probe 2 runs with {colony / 'sc_neurocore'}"
    copied = {p.name for p in (colony / "sc_neurocore").rglob("*") if p.is_dir()}
    assert "layers" in copied
    assert "__pycache__" not in copied


def test_a_package_in_the_folder_is_kept(tmp_path: Path) -> None:
    """A second copy into the same folder is refused before anything changes."""
    kept = tmp_path / "sc_neurocore" / "mine.py"
    kept.parent.mkdir()
    kept.write_text("x = 1\n", encoding="utf-8")
    with chdir(tmp_path), pytest.raises(FileExistsError):
        VonNeumannProbe(probe_id=1).replicate(".")
    assert [p.name for p in tmp_path.rglob("*")] == ["sc_neurocore", "mine.py"]
    assert kept.read_text(encoding="utf-8") == "x = 1\n"


def test_a_folder_outside_the_working_directory_is_refused(tmp_path: Path) -> None:
    """The parent folder is refused, and a name that only begins like the folder's is as well."""
    inside = tmp_path / "work"
    inside.mkdir()
    with chdir(inside):
        for outside in ("..", str(tmp_path / "workshop")):
            with pytest.raises(ValueError, match="working directory"):
                VonNeumannProbe(probe_id=1).replicate(outside)
    assert list(tmp_path.iterdir()) == [inside]


def test_a_folder_inside_the_library_is_refused() -> None:
    """The library is never copied into itself."""
    package = Path(sc_neurocore.__file__).parent
    with chdir(package), pytest.raises(ValueError, match="outside the library"):
        VonNeumannProbe(probe_id=1).replicate("colony")
    assert not (package / "colony").exists()
