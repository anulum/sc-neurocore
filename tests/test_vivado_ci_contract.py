# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Pinned coverage omit of the Vivado runner

"""Hold the Vivado runner's coverage omit to one path and to its real-Vivado measurement.

Hosted runners have no Vivado, so ``safety_cert/_vivado_runner.py``, which only finds, starts and waits on
Vivado, cannot run in the hosted coverage union. The owner pinned its omit on 2026-12-01, as for
``network/mpi_runner.py``. These tests keep that omit to exactly the runner and bind the runner's bytes to
their measurement with real Vivado on the build host: any change to the module fails here until a new
real-Vivado measurement is recorded in ``tests/fixtures/vivado_runner_ml350_coverage.json``.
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
PATTERN = "${SC_NEUROCORE_SOURCE_ROOT-*}/" + RUNNER
FIXTURE = ROOT / "tests/fixtures/vivado_runner_ml350_coverage.json"


def _omit() -> list[str]:
    """Return the coverage run's omit patterns from ``pyproject.toml``."""
    configuration = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return cast(list[str], configuration["tool"]["coverage"]["run"]["omit"])


def _record() -> dict[str, Any]:
    """Return the stored real-Vivado measurement of the runner."""
    return cast(dict[str, Any], json.loads(FIXTURE.read_text(encoding="utf-8")))


def test_the_runner_is_the_only_omitted_safety_cert_module() -> None:
    """Only the runner of the safety certificate package is omitted, by exactly one pattern."""
    assert [pattern for pattern in _omit() if "safety_cert" in pattern] == [PATTERN]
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
    assert omitted == [RUNNER]


def test_the_omitted_runner_is_the_module_measured_with_real_vivado() -> None:
    """The runner's bytes are the measured ones, which covered every line and arc."""
    record = _record()
    assert record["module"] == RUNNER
    assert hashlib.sha256((ROOT / RUNNER).read_bytes()).hexdigest() == record["module_sha256"]
    measurement = record["measurement"]
    assert measurement["executable_lines"] > 0
    assert measurement["missing_lines"] == []
    assert measurement["missing_arcs"] == []
    assert measurement["tool"].startswith("vivado v")
    assert "tests/test_vivado_route_evidence.py" in measurement["tests"]


def test_the_omit_comment_names_the_pin_and_its_evidence() -> None:
    """The comment above the omit names this test and the measurement fixture."""
    lines = (ROOT / "pyproject.toml").read_text(encoding="utf-8").splitlines()
    index = lines.index(f'    "{PATTERN}",')
    comment: list[str] = []
    while lines[index - 1].lstrip().startswith("#"):
        index -= 1
        comment.insert(0, lines[index])
    text = " ".join(comment)
    assert "tests/test_vivado_ci_contract.py" in text
    assert "tests/fixtures/vivado_runner_ml350_coverage.json" in text
