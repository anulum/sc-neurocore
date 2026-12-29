# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hosts without the backends of an analysis module

"""Ask an analysis module for each of its backends on hosts that do not have them.

A host is an installation of the package whose libraries are missing, damaged or made for
something else, run by an interpreter without the engine and the Julia bridge. The module meets
its own reasons to refuse, and nothing in the running process is replaced.
"""

from __future__ import annotations

import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from tests.studio_linked_installation import linked_installation, run_in_installation
from tests.studio_reduced_interpreter import reduced_interpreter
from tools.host_limits import time_limit

#: What a host has in place of the libraries: nothing, files that are no libraries, or libraries
#: and an engine with other functions.
HOSTS = ("absent", "damaged", "foreign")

#: Follows the text of a test, which defines ``cases`` from a name to a call with a backend.
_REPORT = """
import json, sys

def ask(call, backend):
    try:
        return call(backend)
    except RuntimeError as error:
        return str(error)

print(json.dumps({name: {backend: ask(call, backend) for backend in sys.argv[1:]}
                  for name, call in cases.items()}))
"""


def bare_interpreter(root: Path) -> Path:
    """Return an interpreter without the engine and the Julia bridge.

    Parameters
    ----------
    root : Path
        An absent directory for its environment.

    Returns
    -------
    Path
        The interpreter.
    """
    return reduced_interpreter(root, withheld=["sc-neurocore-engine", "juliacall"])


def answers(
    root: Path,
    interpreter: Path,
    host: str,
    *,
    module: str,
    libraries: Mapping[str, str],
    cases: str,
) -> dict[str, dict[str, Any]]:
    """Lay out a host in ``root`` and ask a module there for every backend.

    Parameters
    ----------
    root : Path
        An empty directory of the test.
    interpreter : Path
        What :func:`bare_interpreter` returned.
    host : str
        One of :data:`HOSTS`.
    module : str
        The package-relative file of the module, which finds its libraries from its own place.
    libraries : Mapping[str, str]
        The package-relative library of each compiled language.
    cases : str
        Python source that defines ``cases``, a dictionary from a name to a function that takes
        a backend and returns a value for JSON.

    Returns
    -------
    dict[str, dict[str, Any]]
        For each case the value of each backend, or the text of its refusal.
    """
    installed = linked_installation(root, real_files=[module], withheld=libraries.values())
    for library in libraries.values():
        path = installed / "sc_neurocore" / library
        if host == "damaged":
            path.write_text("no library", encoding="utf-8")
        elif host == "foreign":
            subprocess.run(
                ["cc", "-shared", "-fPIC", "-x", "c", "-o", str(path), "-"],
                input=b"int another_function(void) { return 0; }",
                check=True,
                timeout=time_limit(60),
            )
    if host == "foreign":
        engine = installed / "sc_neurocore_engine"
        engine.mkdir()
        (engine / "__init__.py").write_text('"""An engine without these functions."""\n')
    backends = ("python", "auto", "rust", "julia", *libraries)
    return run_in_installation(installed, cases + _REPORT, *backends, interpreter=interpreter)


__all__ = ["HOSTS", "answers", "bare_interpreter"]
