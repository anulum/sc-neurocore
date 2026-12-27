# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Search path with chosen programs only

"""Run code that finds the named installed programs and no other."""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def only_tools(folder: Path, *names: str) -> Iterator[None]:
    """Limit the search path of this process to links to the named programs.

    Parameters
    ----------
    folder : Path
        New folder for the links.
    *names : str
        Programs that are installed here.

    Yields
    ------
    None
        While the limited search path is in force.
    """
    folder.mkdir()
    for name in names:
        installed = shutil.which(name)
        assert installed is not None, f"{name} is not installed"
        (folder / name).symlink_to(installed)
    former = os.environ["PATH"]
    os.environ["PATH"] = str(folder)
    try:
        yield
    finally:
        os.environ["PATH"] = former
