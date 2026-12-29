# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Interpreters in which chosen distributions are genuinely not installed

"""Make a real interpreter environment without chosen installed distributions.

Whether an optional dependency is installed differs between environments, and it
cannot be removed from a shared one. A reduced interpreter is a virtual
environment made by the standard ``venv`` module whose ``site-packages`` links
every entry of the running interpreter's ``site-packages`` except those that
belong to the withheld distributions and to every distribution that requires one
of them. Importing a withheld package there fails exactly as it does where the
package was never installed; every other installed package, the path
configuration files included, is the one this interpreter uses.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import sysconfig
from collections.abc import Iterable, Mapping
from importlib import metadata
from pathlib import Path
from typing import Any

import sc_neurocore
from tools.host_limits import time_limit

#: The directory the running interpreter imports ``sc_neurocore`` from; a reduced
#: interpreter imports the same code.
PACKAGE_ROOT = Path(sc_neurocore.__file__).resolve().parents[1]


def _canonical(name: str) -> str:
    """Return a distribution name in its normalised form."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _required(distribution: metadata.Distribution) -> set[str]:
    """Return the normalised names a distribution requires outside its optional extras."""
    names = set()
    for requirement in distribution.requires or ():
        declared, _, marker = requirement.partition(";")
        if "extra" in marker:
            continue
        match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", declared)
        if match is not None:
            names.add(_canonical(match.group(1)))
    return names


def _entries(distribution: metadata.Distribution) -> set[str]:
    """Return the top-level ``site-packages`` entries a distribution installed."""
    entries = set()
    for file in distribution.files or ():
        first = Path(file).parts[0]
        if first != ".." and first != "__pycache__":
            entries.add(first)
    return entries


def reduced_interpreter(root: Path, *, withheld: Iterable[str]) -> Path:
    """Make a virtual environment at ``root`` without the withheld distributions.

    Parameters
    ----------
    root : Path
        An absent directory for the environment.
    withheld : iterable of str
        Distribution names to leave out. Every installed distribution that
        requires one of them, outside its optional extras, is left out too.

    Returns
    -------
    Path
        The environment's interpreter.

    Raises
    ------
    ValueError
        A withheld distribution shares a top-level entry with a kept one, so
        the two cannot be separated by linking whole entries.
    """
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(root)],
        capture_output=True,
        timeout=time_limit(600),
        check=True,
    )
    paths = {"base": str(root), "platbase": str(root)}
    # Keyed by source, so a shared purelib and platlib is linked once, to purelib.
    directories = {
        Path(sysconfig.get_path(key)): Path(sysconfig.get_path(key, "venv", paths))
        for key in ("platlib", "purelib")
    }
    # Each distribution's name, requirements and entries, read once.
    installed = [
        (_canonical(distribution.metadata["Name"]), _required(distribution), _entries(distribution))
        for distribution in metadata.distributions(path=[str(source) for source in directories])
    ]
    names = {_canonical(name) for name in withheld}
    while True:
        dependants = {name for name, required, _ in installed if required & names}
        if dependants <= names:
            break
        names |= dependants
    left_out: set[str] = set()
    kept: set[str] = set()
    for name, _, entries in installed:
        if name in names:
            left_out |= entries
        else:
            kept |= entries
    if left_out & kept:
        raise ValueError(f"shared top-level entries: {sorted(left_out & kept)}")
    for source, target in directories.items():
        target.mkdir(parents=True, exist_ok=True)
        for entry in source.iterdir():
            if entry.name not in left_out and entry.name != "__pycache__":
                (target / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    scripts = Path(sysconfig.get_path("scripts", "venv", paths))
    return scripts / ("python.exe" if os.name == "nt" else "python")


def run_in_reduced_interpreter(
    python: Path,
    script: str,
    *arguments: str,
    environment: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run ``script`` in a ``-B`` child of ``python`` and return its last JSON line.

    Parameters
    ----------
    python : Path
        A reduced interpreter.
    script : str
        Python source; its last printed line must be one JSON object.
    *arguments : str
        Passed to the script as ``sys.argv[1:]``.
    environment : mapping of str to str, optional
        Variables set for the child only.

    Returns
    -------
    dict
        The decoded last line of the child's standard output.
    """
    completed = subprocess.run(
        [str(python), "-B", "-c", script, *arguments],
        capture_output=True,
        text=True,
        env={**os.environ, **(environment or {}), "PYTHONPATH": str(PACKAGE_ROOT)},
        timeout=time_limit(1800),
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    answer: dict[str, Any] = json.loads(completed.stdout.strip().splitlines()[-1])
    return answer
