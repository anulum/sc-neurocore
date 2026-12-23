# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the source files that tests of the whole package read

"""Name the modules of the package without what a local toolchain put beside them."""

from __future__ import annotations

from pathlib import Path

from tools.benchmark_evidence_gate import tracked_files


def shipped_module_paths(src: Path) -> list[Path]:
    """Return the Python files of ``sc_neurocore`` under ``src`` that the repository ships.

    In a Git work tree whose top is the parent of ``src``, these are the files Git tracks, so an
    ignored environment inside the package (an installed Mojo toolchain with its own Python
    library, say) is never read. Elsewhere, a packaged or temporary tree, every file is walked.

    Parameters
    ----------
    src : Path
        The source root that holds ``sc_neurocore``.

    Returns
    -------
    list of Path
        The modules, sorted.
    """
    tracked = tracked_files(src.parent, f"{src.name}/sc_neurocore")
    if tracked is None:
        return sorted((src / "sc_neurocore").rglob("*.py"))
    return sorted(src.parent / name for name in tracked if name.endswith(".py"))
