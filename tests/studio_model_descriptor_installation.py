# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Real installations whose model descriptors a test may damage

"""Lay out a real installation with its own model descriptor copies and ask its Studio API.

The descriptor reader finds the committed descriptors beside its own file. A
test that needs a damaged or unreadable descriptor lays out a linked
installation where the reader is a real copy beside descriptor copies, damages
the copy, and asks the installation's Studio API in a child interpreter.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from sc_neurocore.neurons.model_catalogue import descriptor_path
from tests.studio_linked_installation import (
    SOURCE_PACKAGE,
    linked_installation,
    run_in_installation,
)

#: Ask a real installation's Studio API for one catalogue route and report the answer and the log.
_CATALOGUE_ROUTE = """
import io
import json
import logging
import sys

from starlette.testclient import TestClient

from sc_neurocore.neurons import model_catalogue
from sc_neurocore.studio.app import create_app

captured = io.StringIO()
logging.getLogger().addHandler(logging.StreamHandler(captured))
with TestClient(
    create_app(),
    base_url="http://127.0.0.1",
    raise_server_exceptions=False,
    headers={"sec-fetch-site": "none"},
) as client:
    response = client.get(sys.argv[1])
print(json.dumps({
    "origin": model_catalogue.__file__,
    "status": response.status_code,
    "body": response.json(),
    "log": captured.getvalue(),
}))
"""


def installation_with_descriptors(
    root: Path,
    model: str,
    *,
    real_files: tuple[str, ...] = (),
    copied: tuple[str, ...] = (),
) -> tuple[Path, Path]:
    """Lay out a real installation whose descriptor reader sits beside its own descriptor copies.

    Parameters
    ----------
    root : Path
        An absent directory for the installation.
    model : str
        The model class whose descriptor copy is returned.
    real_files : tuple of str, optional
        Further modules, relative to the package, to lay out as real copies
        rather than links, so that a child's coverage of them counts under the
        repository's own file names.
    copied : tuple of str, optional
        Further resource directories, relative to the package, to lay out as
        copies rather than links, so that a test may change them without
        changing the checkout.

    Returns
    -------
    tuple of Path
        The installation's import root and its copy of the model's descriptor.
    """
    source = linked_installation(
        root,
        real_files=["neurons/model_catalogue.py", *real_files],
        withheld=["neurons/model_descriptors", *copied],
    )
    for directory in ("neurons/model_descriptors", *copied):
        shutil.copytree(SOURCE_PACKAGE / directory, source / "sc_neurocore" / directory)
    descriptors = source / "sc_neurocore" / "neurons" / "model_descriptors"
    return source, descriptors / descriptor_path(model).name


def ask_installation(source: Path, route: str, storage: Path) -> dict[str, Any]:
    """Ask the installation's API for ``route`` and check it read its own descriptors.

    Parameters
    ----------
    source : Path
        The installation's import root.
    route : str
        The Studio route to request with GET.
    storage : Path
        A directory for the child's Studio storage locations.

    Returns
    -------
    dict
        The status, the JSON body and the log of the child's request.
    """
    answer = run_in_installation(
        source,
        _CATALOGUE_ROUTE,
        route,
        environment={
            "SC_NEUROCORE_STUDIO_JOB_ROOT": str(storage / "jobs"),
            "SC_NEUROCORE_STUDIO_PROJECT_ROOT": str(storage / "projects"),
            "SC_NEUROCORE_STUDIO_AUDIT_LOG_PATH": str(storage / "audit.jsonl"),
        },
    )
    assert Path(answer["origin"]) == source / "sc_neurocore" / "neurons" / "model_catalogue.py"
    return answer
