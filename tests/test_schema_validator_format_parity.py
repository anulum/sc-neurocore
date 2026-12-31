# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Schema validator TOML and JSON parity tests

"""Validate semantic parity between authored TOML and JSON schema variants."""

from __future__ import annotations

from pathlib import Path
from typing import Any


from sc_neurocore.neurons.schema_validator import SchemaError
from tests.schema_validator_contract_support import (
    _levels,
    _valid_schema,
    _write_schema_files,
)
from tests.studio_linked_installation import linked_installation, run_in_installation


def _errors_of(root: Path, name: str, toml: str, data: dict[str, Any]) -> list[SchemaError]:
    """Validate a schema that an installation ships in both formats."""
    source = linked_installation(
        root,
        real_files=["neurons/schema_validator.py", "neurons/model_schemas/adex.toml"],
    )
    schemas = source / "sc_neurocore/neurons/model_schemas"
    _write_schema_files(schemas, name, toml=toml, data=data)
    script = """
import json, sys
from sc_neurocore.neurons.schema_validator import validate_schema
print(json.dumps([vars(error) for error in validate_schema(sys.argv[1])]))
"""
    answer: Any = run_in_installation(source, script, name)
    return [SchemaError(**error) for error in answer]


def test_validate_schema_flags_toml_json_key_mismatch(tmp_path: Path) -> None:
    """When both formats exist but their state keys differ, parity reports a mismatch."""
    toml_text = (
        '[metadata]\nschema_version = 1\nname = "mm"\n'
        "[state]\nv = 0.0\n"
        '[dynamics]\nv = "v + I"\n'
        '[integration]\ndt = 0.1\nmethod = "euler"\n'
    )
    json_data = {
        "metadata": {"schema_version": 1, "name": "mm"},
        "state": {"w": 0.0},
        "dynamics": {"w": "w + I"},
        "integration": {"dt": 0.1, "method": "euler"},
    }
    errors = _errors_of(tmp_path, "mm", toml_text, json_data)

    assert _levels(errors, "TOML/JSON key mismatch in 'state'")


def test_validate_schema_flags_toml_json_value_mismatch(tmp_path: Path) -> None:
    """Equal section keys cannot hide a different authored timestep value."""
    toml_text = (
        '[metadata]\nschema_version = 1\nname = "mm"\n'
        "[state]\nv = 0.0\n"
        '[dynamics]\nv = "v + I"\n'
        '[integration]\ndt = 0.1\nmethod = "euler"\n'
    )
    json_data = _valid_schema()
    json_data["metadata"]["name"] = "mm"
    json_data["integration"]["dt"] = 0.2
    errors = _errors_of(tmp_path, "mm", toml_text, json_data)

    assert _levels(errors, "TOML/JSON value mismatch in 'integration'")


def test_validate_schema_flags_v2_knowledge_layer_value_mismatch(tmp_path: Path) -> None:
    """Version 2 authored knowledge cannot drift between TOML and JSON."""
    toml_text = (
        '[metadata]\nschema_version = 2\nname = "v2-mm"\n'
        "[state]\nv = 0.0\n"
        '[dynamics]\nv = "v + I"\n'
        '[integration]\ndt = 0.1\nmethod = "euler"\n'
        '[science]\nequations_as_published = "dv/dt = v + I"\n'
    )
    json_data = _valid_schema()
    json_data["metadata"] = {"schema_version": 2, "name": "v2-mm"}
    json_data["science"] = {"equations_as_published": "dv/dt = -v + I"}
    errors = _errors_of(tmp_path, "v2-mm", toml_text, json_data)

    assert _levels(errors, "TOML/JSON value mismatch in 'science'")


def test_validate_schema_reports_malformed_v2_layer_without_parity_crash(tmp_path: Path) -> None:
    """Paired non-object v2 layers report structural errors without crashing."""
    toml_text = (
        'science = ["not-an-object"]\n'
        '[metadata]\nschema_version = 2\nname = "v2-bad"\n'
        "[state]\nv = 0.0\n"
        '[dynamics]\nv = "v + I"\n'
        '[integration]\ndt = 0.1\nmethod = "euler"\n'
    )
    json_data = _valid_schema()
    json_data["metadata"] = {"schema_version": 2, "name": "v2-bad"}
    json_data["science"] = ["not-an-object"]
    errors = _errors_of(tmp_path, "v2-bad", toml_text, json_data)

    assert len(_levels(errors, "Section 'science' must be an object")) == 2
