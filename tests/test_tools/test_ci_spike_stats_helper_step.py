# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The hosted suite runs the spike statistics with their Rust helper

"""One leg of the hosted suite builds the Rust helper of the spike statistics.

Without the helper the tests that compare it with the Python code are skipped. The legs that
measure coverage run without it, so that the Python code is what they measure.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tools.ci_workflow_inventory import ci_job

ROOT = Path(__file__).resolve().parents[2]
NAME = "Build spike_stats_core PyO3 extension"


def _steps() -> list[dict[str, Any]]:
    """Return the steps of the hosted job that runs the test suite.

    Returns
    -------
    list[dict[str, Any]]
        The steps in their order.
    """
    steps: list[dict[str, Any]] = ci_job("test")["steps"]
    return steps


def test_the_leg_without_coverage_builds_and_imports_the_helper() -> None:
    """The step builds the locked crate, puts it beside the package and imports it there."""
    [step] = [step for step in _steps() if step.get("name") == NAME]
    script = str(step["run"])

    assert step["if"] == "${{ !matrix.coverage }}"
    assert "cargo build --release --locked --manifest-path crates/spike_stats_core/Cargo.toml" in (
        script
    )
    assert "src/sc_neurocore/analysis/spike_stats/spike_stats_core${EXT_SUFFIX}" in script
    assert "from sc_neurocore.analysis.spike_stats import spike_stats_core" in script
    assert (ROOT / "crates/spike_stats_core/Cargo.lock").is_file()


def test_the_helper_is_built_before_the_suite_of_that_leg_runs() -> None:
    """The step stands before the first step that starts the sharded suite."""
    steps = _steps()
    built = next(index for index, step in enumerate(steps) if step.get("name") == NAME)
    suite = next(
        index for index, step in enumerate(steps) if "run_full_cov.sh" in str(step.get("run"))
    )

    assert built < suite


def test_a_leg_without_coverage_exists() -> None:
    """The matrix holds a Python version whose leg does not measure coverage."""
    legs = ci_job("test")["strategy"]["matrix"]["include"]

    assert [
        leg["python-minor"] for leg in legs if "python-version" in leg and "coverage" not in leg
    ]
