# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Schema validator file discovery tests

"""An installation without one or both files of a bundled schema says which is missing."""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_neurocore.neurons.schema_validator import validate_schema
from tests.studio_linked_installation import linked_installation, run_in_installation

_NAME = "escape_rate"
_FILES = {suffix: f"neurons/model_schemas/{_NAME}.{suffix}" for suffix in ("toml", "json")}
_VALIDATE = """
import json
import sys

from sc_neurocore.neurons import schema_validator

found = schema_validator.validate_schema(sys.argv[1])
print(json.dumps({
    "module": schema_validator.__file__,
    "found": [[error.level, error.message] for error in found],
}))
"""


@pytest.mark.parametrize(
    ("missing", "level", "message"),
    [
        (("json",), "warning", f"Missing JSON version for '{_NAME}'"),
        (("toml",), "warning", f"Missing TOML version for '{_NAME}'"),
        (("toml", "json"), "error", f"No schema files found for '{_NAME}'"),
    ],
    ids=["json", "toml", "both"],
)
def test_a_missing_schema_file_is_named(
    tmp_path: Path, missing: tuple[str, ...], level: str, message: str
) -> None:
    """The file that is left is still read and validated, and it holds no other fault."""
    source = linked_installation(
        tmp_path,
        real_files=["neurons/schema_validator.py"],
        withheld=[_FILES[suffix] for suffix in missing],
    )

    answer = run_in_installation(source, _VALIDATE, _NAME)

    assert Path(answer["module"]).is_relative_to(source)
    assert answer["found"] == [[level, message]]


def test_a_complete_schema_has_no_finding() -> None:
    """Both files of the same schema are bundled, valid and equal."""
    assert validate_schema(_NAME) == []


def test_an_unknown_name_has_no_schema_files() -> None:
    """A name that no file carries yields one error."""
    (error,) = validate_schema("ghost")
    assert (error.level, error.message) == ("error", "No schema files found for 'ghost'")
