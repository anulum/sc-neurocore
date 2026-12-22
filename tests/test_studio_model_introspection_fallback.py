# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio catalogue fallback for models without a descriptor

"""Hold the public catalogue to every registered model when descriptors are missing.

The catalogue reads each model's committed descriptor and falls back to code
introspection when that file is absent. A copy of the package with its
descriptor files really removed is imported in a child interpreter, and the
public ``list_models`` and ``get_model_detail`` answer from the fallback for
every registered model: the one plain-class model, the one model with a fixed
class-level step, models without state fields, models outside every named
category and a conductance model whose state names carry a parameter prefix.

Not reached, by design: the introspection branches for inputs no registered
model has (an unreadable constructor signature, variadic or non-numeric
constructor keywords, an unusable class-level step). They stay in the code under
licensed pragmas, two tests here hold that no registered model needs them, and
the coverage debt page registers them.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.neurons.model_registry import MODEL_MODULES

REPOSITORY = Path(__file__).resolve().parents[1]

_CHILD = """
import json, sys
import sc_neurocore
from sc_neurocore.studio.model_catalogue import get_model_detail, list_models

keys = ("metadata_state", "dt", "n_state_vars", "state_var_names", "category", "family")
rows = {row["name"]: {key: row[key] for key in keys} for row in list_models()}
details = {}
for name in sys.argv[1:]:
    detail = get_model_detail(name)
    details[name] = {
        "dt": detail["dt"],
        "state_var_names": [entry["name"] for entry in detail["state_vars"]],
        "state_defaults": [entry["default"] for entry in detail["state_vars"]],
        "params": [entry["name"] for entry in detail["params"]],
    }
print(json.dumps({"origin": sc_neurocore.__file__, "rows": rows, "details": details}))
"""

PLAIN = "HybridFisherPosnerLIFNeuron"
FIXED_STEP = "IntegerQIFNeuron"
STATELESS = "ArcaneNeuron"
UNCATEGORISED = "ATypeKNeuron"
CONDUCTANCE = "COBALIFNeuron"


@pytest.fixture(scope="module")
def without_descriptors(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Any]]:
    """Import a package copy whose descriptor files are removed and read the public catalogue."""
    root = tmp_path_factory.mktemp("package")
    package = root / "src" / "sc_neurocore"
    shutil.copytree(
        REPOSITORY / "src" / "sc_neurocore",
        package,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    descriptors = sorted((package / "neurons" / "model_descriptors").glob("*.toml"))
    assert descriptors, "the copied package carries the descriptor corpus"
    for descriptor in descriptors:
        descriptor.unlink()
    child = subprocess.run(
        [sys.executable, "-c", _CHILD, PLAIN, FIXED_STEP, STATELESS, UNCATEGORISED, CONDUCTANCE],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(root / "src")},
        cwd=root,
        timeout=600,
        check=False,
    )
    assert child.returncode == 0, child.stderr
    result: dict[str, Any] = json.loads(child.stdout.strip().splitlines()[-1])
    assert Path(result["origin"]).is_relative_to(package)
    yield result


def test_every_registered_model_falls_back_to_a_well_formed_entry(
    without_descriptors: dict[str, Any],
) -> None:
    """Each model without a descriptor is listed from code: a state, a positive step, a category."""
    rows = without_descriptors["rows"]
    assert set(rows) == set(MODEL_MODULES)
    for name, row in rows.items():
        assert row["metadata_state"] == "unavailable", name
        assert row["n_state_vars"] == len(row["state_var_names"]) >= 1, name
        assert math.isfinite(row["dt"]) and row["dt"] > 0.0, name
        assert row["category"] == row["family"] and row["category"] not in ("", "unknown"), name


def test_the_plain_class_model_lists_its_numeric_constructor_keywords(
    without_descriptors: dict[str, Any],
) -> None:
    """The model that is not a dataclass is read from its constructor: its step and parameters."""
    detail = without_descriptors["details"][PLAIN]
    assert detail["dt"] == 1.0
    assert detail["params"] == [
        "v_rest",
        "v_threshold",
        "v_reset",
        "tau_m",
        "atp_initial",
        "atp_consumption",
        "atp_basal_regeneration",
        "n_sites",
    ]
    # None of its keywords is a state variable, so the membrane voltage stands in.
    assert (detail["state_var_names"], detail["state_defaults"]) == (["v"], [-65.0])


def _registered_class(name: str) -> type:
    """Import the class of a registered model."""
    module = importlib.import_module(f"sc_neurocore.neurons.models.{MODEL_MODULES[name]}")
    found: type = getattr(module, name)
    return found


def test_every_registered_plain_class_takes_only_numbers() -> None:
    """No registered class needs a constructor argument that the catalogue would leave out."""
    plain = [
        name for name in MODEL_MODULES if not dataclasses.is_dataclass(_registered_class(name))
    ]
    assert PLAIN in plain
    for name in plain:
        for argument in inspect.signature(_registered_class(name)).parameters.values():
            assert argument.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD, (name, argument)
            assert argument.name != "self", name
            assert type(argument.default) in {int, float}, (name, argument)


def test_every_step_fixed_on_a_registered_class_is_positive() -> None:
    """A step that belongs to the class is a real time base."""
    steps = {
        name: step
        for name in MODEL_MODULES
        if isinstance(
            step := inspect.getattr_static(_registered_class(name), "dt", None), (int, float)
        )
    }
    assert FIXED_STEP in steps
    assert all(math.isfinite(step) and step > 0.0 for step in steps.values()), steps


def test_a_fixed_class_step_is_the_listed_time_base(without_descriptors: dict[str, Any]) -> None:
    """The integer model's class-level step of 1, not the Studio default, is its listed step."""
    assert without_descriptors["rows"][FIXED_STEP]["dt"] == 1.0
    assert without_descriptors["details"][FIXED_STEP]["dt"] == 1.0


def test_a_model_without_state_fields_lists_the_membrane_voltage(
    without_descriptors: dict[str, Any],
) -> None:
    """A model with no recognised state field is given the membrane voltage at rest."""
    detail = without_descriptors["details"][STATELESS]
    assert (detail["state_var_names"], detail["state_defaults"]) == (["v"], [-65.0])


def test_a_model_outside_every_named_category_is_listed_as_other(
    without_descriptors: dict[str, Any],
) -> None:
    """A model whose name matches no category rule is grouped under ``Other``."""
    assert without_descriptors["rows"][UNCATEGORISED]["category"] == "Other"


def test_known_state_names_win_over_parameter_prefixes(without_descriptors: dict[str, Any]) -> None:
    """The conductances ``g_e`` and ``g_i`` are state variables, not ``g_`` parameters."""
    detail = without_descriptors["details"][CONDUCTANCE]
    assert {"g_e", "g_i"} <= set(detail["state_var_names"])
    assert not {"g_e", "g_i"} & set(detail["params"])
