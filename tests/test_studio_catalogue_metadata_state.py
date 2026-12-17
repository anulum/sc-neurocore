# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Catalogue metadata health and identity conservation

"""Exercise catalogue discovery and retained diagnostics through library and HTTP APIs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.neurons.model_identity import identity_registry
from sc_neurocore.neurons.model_registry import MODEL_MODULES
from sc_neurocore.studio import model_catalogue as catalogue
from tests.studio_linked_installation import run_in_installation
from tests.studio_model_descriptor_installation import (
    ask_installation,
    installation_with_descriptors,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


#: Read a real installation's catalogue with one corrupt descriptor through every surface.
_DEGRADED_CATALOGUE = """
import importlib.util
import json
import logging
import sys
from pathlib import Path

from starlette.testclient import TestClient

from sc_neurocore.neurons import model_identity
from sc_neurocore.studio import model_catalogue as catalogue
from sc_neurocore.studio.app import create_app

logging.disable(logging.CRITICAL)
victim, tool = sys.argv[1], Path(sys.argv[2])
rows = catalogue.list_models()
row = next(entry for entry in rows if entry["name"] == victim)
healthy = next(entry for entry in rows if entry["metadata_state"] == catalogue.METADATA_STATE_AVAILABLE)
facets = catalogue.model_facets()
with TestClient(create_app(), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}) as client:
    response = client.get("/api/models")
http_row = next(entry for entry in response.json() if entry["name"] == victim)
spec = importlib.util.spec_from_file_location("runtime_state_conformance", tool)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
names = module.model_names()
registry = model_identity.identity_registry()
print(json.dumps({
    "origin": catalogue.__file__,
    "rows": len(rows),
    "row": {"metadata_state": row["metadata_state"], "metadata_error": row["metadata_error"]},
    "row_keys": sorted(row),
    "healthy_keys": sorted(healthy),
    "invalid_rows": [entry["name"] for entry in rows if entry["metadata_state"] == catalogue.METADATA_STATE_INVALID],
    "facets": {
        "total": facets["total"],
        "invalid": facets["metadata_states"][catalogue.METADATA_STATE_INVALID],
        "invalid_models": facets["invalid_models"],
    },
    "http": {
        "status": response.status_code,
        "row": {"metadata_state": http_row["metadata_state"], "metadata_error": http_row["metadata_error"]},
        "text": response.text,
    },
    "conformance": {"count": len(names), "has_victim": victim in names},
    "unreadable": list(model_identity.unreadable_descriptors()),
    "identities": {
        name: {"kind": identity.kind, "label": identity.public_label, "gates": list(identity.missing_gates)}
        for name, identity in registry.items()
    },
}))
"""

#: The registered model whose descriptor is damaged: the first in registry order.
VICTIM = sorted(MODEL_MODULES)[0]


@pytest.fixture(scope="module")
def degraded(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Read a real installation whose first model's descriptor has an unterminated table header.

    The descriptor is a copy in a real installation laid out under the test's
    directory; the catalogue, the identity registry and the HTTP API of that
    installation answer in a child interpreter.
    """
    root = tmp_path_factory.mktemp("degraded")
    source, descriptor = installation_with_descriptors(
        root / "installation",
        VICTIM,
        real_files=("neurons/model_identity.py", "studio/model_catalogue.py"),
    )
    descriptor.write_bytes(descriptor.read_bytes() + b"\n[unterminated\n")
    answer = run_in_installation(
        source,
        _DEGRADED_CATALOGUE,
        VICTIM,
        str(REPO_ROOT / "tools" / "runtime_state_conformance.py"),
        environment={
            "SC_NEUROCORE_STUDIO_JOB_ROOT": str(root / "jobs"),
            "SC_NEUROCORE_STUDIO_PROJECT_ROOT": str(root / "projects"),
            "SC_NEUROCORE_STUDIO_AUDIT_LOG_PATH": str(root / "audit.jsonl"),
        },
    )
    assert Path(answer["origin"]) == source / "sc_neurocore" / "studio" / "model_catalogue.py"
    return answer


def _entry(name: str) -> dict[str, Any]:
    return next(row for row in catalogue.list_models() if row["name"] == name)


def test_every_registered_model_is_listed() -> None:
    """The catalogue enumerates the registry, so a count cannot hide an omission."""
    names = {str(row["name"]) for row in catalogue.list_models()}

    assert names == set(MODEL_MODULES)


def test_a_healthy_entry_declares_available_metadata() -> None:
    """A committed descriptor is reported as declared metadata, with no error."""
    row = catalogue.list_models()[0]

    assert row["metadata_state"] == catalogue.METADATA_STATE_AVAILABLE
    assert row["metadata_error"] is None


def test_unreadable_metadata_is_reported_not_omitted(degraded: dict[str, Any]) -> None:
    """The acceptance case: a diagnostic, never a smaller silent success count.

    Only the model whose descriptor is damaged is invalid; every other model
    keeps its declared metadata.
    """
    assert degraded["rows"] == len(MODEL_MODULES)
    assert degraded["row"] == {
        "metadata_state": catalogue.METADATA_STATE_INVALID,
        "metadata_error": "Model metadata unavailable",
    }
    assert degraded["invalid_rows"] == [VICTIM]


def test_model_http_response_does_not_expose_descriptor_exception(
    degraded: dict[str, Any],
) -> None:
    """The public catalogue reports a fault without its internal exception."""
    assert degraded["http"]["status"] == 200
    assert degraded["http"]["row"] == {
        "metadata_state": catalogue.METADATA_STATE_INVALID,
        "metadata_error": "Model metadata unavailable",
    }
    assert "Expected ']'" not in degraded["http"]["text"]
    assert "TOMLDecodeError" not in degraded["http"]["text"]


def test_an_invalid_entry_carries_every_key_a_healthy_entry_carries(
    degraded: dict[str, Any],
) -> None:
    """Key parity keeps every consumer working on a corpus with a fault in it."""
    assert degraded["row_keys"] == degraded["healthy_keys"]


def test_facets_census_names_the_invalid_models(degraded: dict[str, Any]) -> None:
    """Corpus health is a census plus names, not a total that quietly shrinks."""
    assert degraded["facets"] == {
        "total": len(MODEL_MODULES),
        "invalid": 1,
        "invalid_models": [VICTIM],
    }


def test_a_registry_that_cannot_be_built_still_lists_every_model(tmp_path: Path) -> None:
    """When no identity can be resolved, every model is still listed, as invalid.

    A schema file that no registered class binds makes the identity registry
    refuse to build. The schema directory is a copy in a real installation
    laid out under the test's directory, with one such file added; the list
    answers with every registered model, each marked invalid, and the
    registry's refusal is logged.
    """
    source, _descriptor = installation_with_descriptors(
        tmp_path / "installation",
        VICTIM,
        real_files=("neurons/model_identity.py", "studio/model_catalogue.py"),
        copied=("neurons/model_schemas",),
    )
    schemas = source / "sc_neurocore" / "neurons" / "model_schemas"
    (schemas / "unbound_profile.json").write_bytes((schemas / "adex.json").read_bytes())

    answer = ask_installation(source, "/api/models", tmp_path)

    assert answer["status"] == 200
    rows = answer["body"]
    assert len(rows) == len(MODEL_MODULES)
    assert {row["metadata_state"] for row in rows} == {catalogue.METADATA_STATE_INVALID}
    assert "'unbound_profile' joins no registered class" in answer["log"]


def test_the_identity_registry_keeps_a_damaged_descriptor_to_its_class(
    degraded: dict[str, Any],
) -> None:
    """One damaged descriptor costs only its own class's declared identity.

    The class keeps the identity its code gives, with the descriptor gate
    open and its name among the unreadable descriptors; every other class has
    exactly the identity it has in a healthy installation.
    """
    healthy = {
        name: {
            "kind": identity.kind,
            "label": identity.public_label,
            "gates": list(identity.missing_gates),
        }
        for name, identity in identity_registry().items()
    }
    identities = degraded["identities"]

    assert degraded["unreadable"] == [VICTIM]
    assert "descriptor" in identities[VICTIM]["gates"]
    assert set(identities) == set(healthy)
    assert {name: value for name, value in identities.items() if name != VICTIM} == {
        name: value for name, value in healthy.items() if name != VICTIM
    }


def test_corpus_revision_separates_a_healthy_corpus_from_a_degraded_one() -> None:
    """A revision that ignored health would call two different corpora the same."""
    healthy = catalogue.corpus_revision(catalogue.list_models())
    degraded = catalogue.corpus_revision(
        [
            {**row, "metadata_state": catalogue.METADATA_STATE_INVALID} if index == 0 else row
            for index, row in enumerate(catalogue.list_models())
        ]
    )

    assert healthy != degraded
    assert len(healthy) == 16


def test_corpus_revision_is_stable_across_entry_order() -> None:
    """Clients comparing revisions must not disagree over listing order."""
    models = catalogue.list_models()

    assert catalogue.corpus_revision(models) == catalogue.corpus_revision(models[::-1])


def test_conformance_scope_keeps_a_model_whose_metadata_broke(
    degraded: dict[str, Any],
) -> None:
    """A list-scoped gate must not go quiet about a model that left the list.

    ``tools/runtime_state_conformance.py`` derives its matrix scope from
    :func:`list_models`. Before this contract a metadata fault removed the model
    from the catalogue and from the gate's scope together, so the gate stopped
    checking exactly the model that had just broken. The tool runs in the
    degraded installation.
    """
    assert degraded["conformance"] == {"count": len(MODEL_MODULES), "has_victim": True}
