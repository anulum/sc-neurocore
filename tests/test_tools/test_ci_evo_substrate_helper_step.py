# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Contract of the hosted step that builds the evolution helper

"""Every leg of the hosted suite builds the native core of the evolution substrate.

Without the core the tests that compare it with the Python code and with the runners in the other
languages are skipped, so its distance would run on no hosted machine.
"""

from __future__ import annotations

from pathlib import Path

from tools.ci_workflow_inventory import ci_job

ROOT = Path(__file__).resolve().parents[2]
NAME = "Build evo_substrate_core PyO3 extension"


def test_every_leg_builds_and_imports_the_core_before_the_suite() -> None:
    """The step has no condition, builds the locked crate, imports it and precedes the suite."""
    steps = ci_job("test")["steps"]
    [built] = [index for index, step in enumerate(steps) if step.get("name") == NAME]
    suite = next(
        index for index, step in enumerate(steps) if "run_full_cov.sh" in str(step.get("run"))
    )
    script = str(steps[built]["run"])

    assert built < suite
    assert "if" not in steps[built]
    assert "cargo build --release --locked" in script
    assert "--manifest-path crates/evo_substrate_core/Cargo.toml" in script
    assert "src/sc_neurocore/evo_substrate/evo_substrate_core${EXT_SUFFIX}" in script
    assert "from sc_neurocore.evo_substrate import evo_substrate_core" in script
    assert (ROOT / "crates/evo_substrate_core/Cargo.lock").is_file()


def test_the_julia_runner_has_its_own_project_before_the_suite() -> None:
    """Every shard prepares the evolution dependencies on the runner's Julia search path."""
    steps = ci_job("test")["steps"]
    [prepare] = [
        i for i, step in enumerate(steps) if step.get("name") == "Prepare Julia evolution runner"
    ]
    suite = next(i for i, step in enumerate(steps) if "run_full_cov.sh" in str(step.get("run")))
    step = steps[prepare]
    script = str(step["run"])
    project = "src/sc_neurocore/accel/julia/evo_substrate"

    assert prepare < suite
    assert "if" not in step
    assert f"julia --startup-file=no --project={project}" in script
    assert "Pkg.instantiate()" in script
    assert "using JSON" in script
    assert (ROOT / project / "Manifest.toml").is_file()
