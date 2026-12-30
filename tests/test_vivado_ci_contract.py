# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Host coverage and real Vivado measurement

"""Require hosted coverage of the entire package and a separate real Vivado measurement.

Icarus exercises the batch lifecycle on hosted Linux. Changes to the runner
also require a recorded run with Vivado on the build host.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
from pathlib import Path
import tomllib
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[1]
RUNNER = "src/sc_neurocore/safety_cert/_vivado_runner.py"
FIXTURE = ROOT / "tests/fixtures/vivado_runner_ml350_coverage.json"


def _omit() -> list[str]:
    """Return the coverage run's omit patterns from ``pyproject.toml``."""
    configuration = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return cast(list[str], configuration["tool"]["coverage"]["run"]["omit"])


def _record() -> dict[str, Any]:
    """Return the stored real-Vivado measurement of the runner."""
    return cast(dict[str, Any], json.loads(FIXTURE.read_text(encoding="utf-8")))


def test_every_safety_cert_module_is_measured() -> None:
    """No explicit or wildcard omission may match a safety certificate module."""
    assert not any("safety_cert" in pattern for pattern in _omit())
    modules = sorted(
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "src/sc_neurocore/safety_cert").rglob("*.py")
    )
    # Coverage reads the pattern's variable, unset, as a leading wildcard over the checkout path.
    read = [pattern.replace("${SC_NEUROCORE_SOURCE_ROOT-*}/", "*/") for pattern in _omit()]
    omitted = [
        module
        for module in modules
        if any(fnmatch.fnmatch((ROOT / module).as_posix(), p) for p in read)
    ]
    assert RUNNER in modules
    assert omitted == []


def test_the_runner_is_the_module_measured_with_real_vivado() -> None:
    """The runner's bytes are the measured ones, which covered every line and arc."""
    record = _record()
    assert record["module"] == RUNNER
    assert hashlib.sha256((ROOT / RUNNER).read_bytes()).hexdigest() == record["module_sha256"]
    measurement = record["measurement"]
    assert measurement["executable_lines"] > 0
    assert measurement["covered_branches"] > 0
    assert measurement["missing_lines"] == []
    assert measurement["missing_arcs"] == []
    assert measurement["tool"].startswith("vivado v")
    assert "tests/test_vivado_route_evidence.py" in measurement["tests"]


def test_the_coverage_configuration_names_the_pin_and_its_evidence() -> None:
    """The coverage configuration still identifies the independent Vivado proof."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8").split("[tool.coverage.run]")[1]
    text = text.split("[tool.coverage.report]")[0]
    assert "tests/test_vivado_ci_contract.py" in text
    assert "tests/fixtures/vivado_runner_ml350_coverage.json" in text
