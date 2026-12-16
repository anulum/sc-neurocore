# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Candidate comparison resource integrity

"""Keep a genuinely corrupt parent schema out of candidate refusal diagnostics.

The corrupt schema lives in a real installation laid out under the test's
directory: the schema reader is a real copy beside its own schema copies, and
every other entry links to the source. A child interpreter imports that
installation and answers both through the HTTP route and the review kernel, so
the API process and any worker it launches read the same corrupt resource.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from tests.studio_candidate_support import adex_candidate
from tests.studio_linked_installation import (
    SOURCE_PACKAGE,
    linked_installation,
    run_in_installation,
)

_COMPARE = """
import json, sys
from starlette.testclient import TestClient
from sc_neurocore.neurons import universal_dsl
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.candidate_run import review_packet

document = json.loads(sys.argv[1])
with TestClient(
    create_app(),
    base_url="http://127.0.0.1",
    raise_server_exceptions=False,
    headers={"sec-fetch-site": "none"},
) as client:
    response = client.post("/api/candidates/diff", json={"candidate": document})
try:
    review_packet(document)
except Exception as error:
    review = type(error).__name__
else:
    review = None
print(json.dumps({
    "origin": universal_dsl.__file__,
    "status": response.status_code,
    "body": response.text,
    "review": review,
}))
"""


def test_corrupt_parent_resource_remains_a_generic_server_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read an actual malformed schema without treating corruption as no parent.

    AdEx ships as ``adex.toml`` and ``adex.json``, and the reader prefers TOML;
    the installation keeps only the JSON form, which is the corrupt one.
    """
    source = linked_installation(
        tmp_path / "installation",
        real_files=["neurons/universal_dsl.py"],
        withheld=["neurons/model_schemas"],
    )
    schemas = source / "sc_neurocore" / "neurons" / "model_schemas"
    shutil.copytree(SOURCE_PACKAGE / "neurons" / "model_schemas", schemas)
    (schemas / "adex.toml").unlink()
    raw = b'{"metadata": "private-corrupt-parent-marker",'
    parent = schemas / "adex.json"
    parent.write_bytes(raw)
    monkeypatch.setenv("SC_NEUROCORE_STUDIO_JOB_ROOT", str(tmp_path / "jobs"))
    monkeypatch.setenv("SC_NEUROCORE_STUDIO_AUDIT_LOG_PATH", str(tmp_path / "audit.jsonl"))

    answer = run_in_installation(source, _COMPARE, json.dumps(adex_candidate()))

    assert Path(answer["origin"]) == source / "sc_neurocore" / "neurons" / "universal_dsl.py"
    assert answer["status"] == 500
    assert answer["body"] == "Internal Server Error"
    assert "private-corrupt-parent-marker" not in answer["body"]
    assert answer["review"] == "JSONDecodeError"
    assert parent.read_bytes() == raw
