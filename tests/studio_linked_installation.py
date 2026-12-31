# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Real installations whose chosen modules sit beside their own resources

"""Lay out a real installation of the package and run code inside it in a child interpreter.

Some modules find their resources beside their own file, so a test that needs a
damaged or absent resource cannot change it without changing the checkout. A
linked installation copies just those modules as real files, gives them the
resource directories the test lays out, and links every other entry to the
source, so the code under test is the repository's own. A child interpreter
started with ``-B`` (no bytecode written anywhere) imports that installation and
reports through stdout as JSON.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from tools.host_limits import time_limit

REPOSITORY = Path(__file__).resolve().parents[1]
SOURCE_PACKAGE = REPOSITORY / "src" / "sc_neurocore"


def linked_installation(
    root: Path,
    *,
    real_files: Iterable[str],
    withheld: Iterable[str] = (),
) -> Path:
    """Lay out ``root/src/sc_neurocore`` and return ``root/src`` for ``PYTHONPATH``.

    Parameters
    ----------
    root : Path
        An empty directory owned by the test.
    real_files : Iterable[str]
        Package-relative files copied as real files, for example
        ``"neurons/universal_dsl.py"``, so their own location decides where
        they look for resources.
    withheld : Iterable[str], default=()
        Package-relative entries neither linked nor copied, so the test can lay
        out its own, for example ``"neurons/model_schemas"``.

    Returns
    -------
    Path
        The directory to put on the child's ``PYTHONPATH``.
    """
    copied = {Path(name) for name in real_files}
    left_out = {Path(name) for name in withheld}
    real_directories = {parent for name in copied | left_out for parent in name.parents} - {
        Path(".")
    }
    package = root / "src" / "sc_neurocore"

    def lay(source: Path, destination: Path, relative: Path) -> None:
        destination.mkdir(parents=True, exist_ok=True)
        for entry in source.iterdir():
            entry_relative = relative / entry.name
            if entry.name == "__pycache__" or entry_relative in left_out:
                continue
            if entry_relative in real_directories:
                lay(entry, destination / entry.name, entry_relative)
            elif entry_relative in copied:
                shutil.copy2(entry, destination / entry.name)
            else:
                (destination / entry.name).symlink_to(entry)

    lay(SOURCE_PACKAGE, package, Path("."))
    return root / "src"


def changed_installation(root: Path, file: str, addition: str) -> Path:
    """Lay out an installation in which one module goes on after its committed end.

    A later definition of a name replaces the committed one for the module itself and for everybody who imports it, so
    ``addition`` can put a fault into the code whose guard the test asks.

    Parameters
    ----------
    root : Path
        An empty directory owned by the test.
    file : str
        The package-relative module.
    addition : str
        Python source that follows the committed one.

    Returns
    -------
    Path
        The directory to put on the child's ``PYTHONPATH``.
    """
    source = linked_installation(root, real_files=[file])
    module = source / "sc_neurocore" / file
    module.write_text(f"{module.read_text(encoding='utf-8')}\n\n{addition}", encoding="utf-8")
    return source


def run_in_installation(
    source: Path,
    script: str,
    *arguments: str,
    environment: Mapping[str, str] | None = None,
    interpreter: Path | None = None,
) -> dict[str, Any]:
    """Run ``script`` in a ``-B`` child that imports ``source`` and return its last JSON line.

    Parameters
    ----------
    source : Path
        The directory :func:`linked_installation` returned.
    script : str
        Python source; its last printed line must be one JSON object.
    *arguments : str
        Passed to the script as ``sys.argv[1:]``.
    environment : Mapping[str, str] | None, default=None
        Variables set for the child only, for example Studio's storage
        locations; this process's own environment is left as it is.
    interpreter : Path | None, default=None
        The interpreter of the child, for example a reduced one in which a
        distribution is not installed. Without it the running one is used.

    Returns
    -------
    dict[str, Any]
        The decoded JSON object.
    """
    child = subprocess.run(
        [str(interpreter or sys.executable), "-B", "-c", script, *arguments],
        capture_output=True,
        text=True,
        env={**os.environ, **(environment or {}), "PYTHONPATH": str(source)},
        cwd=source.parent,
        timeout=time_limit(600),
        check=False,
    )
    assert child.returncode == 0, child.stderr
    answer: dict[str, Any] = json.loads(child.stdout.strip().splitlines()[-1])
    return answer


__all__ = ["changed_installation", "linked_installation", "run_in_installation"]
