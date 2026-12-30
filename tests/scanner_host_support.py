# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hosts with chosen security scanners for the tests of the packet and its plans

"""Lay out an interpreter with the scanner programs of a test and nothing else around it."""

from __future__ import annotations

import sys
from pathlib import Path

import packaging


def host(folder: Path, *beside: str, on_path: tuple[str, ...] = ()) -> Path:
    """Lay out an interpreter with programs beside it and others on ``PATH``.

    The profiles of the dependency audit read requirements, so ``packaging`` is the one module
    that the interpreter has besides its own.
    """
    for name, programs in (("python", beside), ("path", on_path)):
        (folder / name).mkdir(parents=True)
        for program in programs:
            file = folder / name / program
            file.write_text(f"#!/bin/sh\n: > '{folder}/started'\n", encoding="utf-8")
            file.chmod(0o755)
    (folder / "python/python").symlink_to(Path(sys.executable).resolve())
    (folder / "modules").mkdir()
    (folder / "modules/packaging").symlink_to(Path(packaging.__file__).parent)
    return folder


def surroundings(folder: Path) -> dict[str, str]:
    """Return the whole environment of a program on a laid-out host."""
    return {"PATH": str(folder / "path"), "PYTHONPATH": str(folder / "modules")}
