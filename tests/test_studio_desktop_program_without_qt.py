# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The desktop program in an installation without Qt

"""Start the desktop program where Qt is not installed."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from tests.studio_reduced_interpreter import PACKAGE_ROOT, reduced_interpreter
from tools.host_limits import time_limit


def test_the_program_says_that_qt_is_missing(tmp_path: Path) -> None:
    """It ends with one sentence and status one, and makes no folder of its own.

    Parameters
    ----------
    tmp_path : Path
        Folder of the test: the interpreter without Qt and an empty home.
    """
    # Qt comes as separate distributions; the others require this one and are left out with it.
    python = reduced_interpreter(tmp_path / "plain", withheld=["PySide6-Essentials"])
    home = tmp_path / "home"
    home.mkdir()
    environment = {name: value for name, value in os.environ.items() if not name.startswith("XDG_")}
    program = subprocess.run(
        [str(python), "-B", "-m", "sc_neurocore.studio.desktop"],
        capture_output=True,
        text=True,
        env={**environment, "HOME": str(home), "PYTHONPATH": str(PACKAGE_ROOT)},
        cwd=tmp_path,
        timeout=time_limit(30.0),
        check=False,
    )
    assert program.returncode == 1, program.stderr
    assert program.stderr == "The Studio desktop runtime is missing Qt WebEngine.\n"
    assert program.stdout == ""
    assert not list(home.iterdir())
