# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Copy of the package source for isolated tests

"""Copy the package as Git holds it, without what a checkout collects beside it."""

from __future__ import annotations

import shutil
from pathlib import Path

from tools.coverage_scope import repository_files

REPOSITORY = Path(__file__).resolve().parents[1]
_PACKAGE = "src/sc_neurocore"


def copy_package(destination: Path, repository: Path = REPOSITORY) -> Path:
    """Copy the files of the package that Git tracks or that are new and not ignored.

    A local build environment inside the source tree can hold gigabytes. It is ignored
    by Git, so it does not reach the copy, and neither do built libraries and caches.

    Parameters
    ----------
    destination : Path
        Folder that becomes the package.
    repository : Path
        Checkout to copy from, by default the one this test runs in.

    Returns
    -------
    Path
        The folder of the copy.
    """
    for file in repository_files(repository, _PACKAGE, include_untracked=True):
        target = destination / file.relative_to(repository / _PACKAGE)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
    return destination
