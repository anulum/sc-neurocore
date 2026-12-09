# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Miri and Kani check the core engine's unsafe surface and arithmetic

"""The engine workflow runs the core engine under Miri and proves its properties with Kani.

``miri`` runs ``crates/core_engine``'s tests, which drive its unsafe C-FFI surface, with the
fuzzing nightly and strict provenance. ``kani`` proves every property of
``crates/core_engine/src/proofs.rs`` for every input. These tests hold both jobs to their pins,
require a Kani harness and a sampled test for every property, and refuse the pointer pattern
Miri found: an input pointer from ``as_ptr()`` invalidated by ``as_mut_ptr()`` on the same
buffer in one call.
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import tomllib

import yaml

ROOT = Path(__file__).resolve().parents[2]
CRATE = ROOT / "crates/core_engine"
PROOFS = CRATE / "src/proofs.rs"
KANI_ACTION = "model-checking/kani-github-action@f838096619a707b0f6b2118cf435eaccfa33e51f"


def _jobs() -> dict[str, dict[str, object]]:
    """Return the jobs of the engine workflow.

    Returns
    -------
    dict
        Job name to job.
    """
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/v3-engine.yml").read_text(encoding="utf-8")
    )
    return workflow["jobs"]


def _fuzzing_nightly() -> str:
    """Return the nightly toolchain the repository's toolchain manifest pins.

    Returns
    -------
    str
        The ``nightly-YYYY-MM-DD`` name.
    """
    with (ROOT / "tools/toolchain_manifest.toml").open("rb") as handle:
        nightly = tomllib.load(handle)["rust"]["nightly"]
    assert re.fullmatch(r"nightly-\d{4}-\d{2}-\d{2}", nightly), nightly
    return nightly


def test_miri_runs_the_core_engine_tests_with_the_pinned_nightly() -> None:
    """The job installs Miri for the manifest's nightly and runs the crate's tests strictly."""
    job = _jobs()["miri"]
    steps = job["steps"]
    assert steps[0]["uses"].startswith("step-security/harden-runner@")
    toolchain = [step for step in steps if str(step.get("uses", "")).startswith("dtolnay/")]
    assert len(toolchain) == 1
    assert toolchain[0]["with"]["toolchain"] == _fuzzing_nightly()
    assert {"miri", "rust-src"} <= {
        c.strip() for c in toolchain[0]["with"]["components"].split(",")
    }
    run = [step for step in steps if "miri test" in str(step.get("run", ""))]
    assert len(run) == 1
    assert run[0]["run"] == (
        f"cargo +{_fuzzing_nightly()} miri test --locked --manifest-path crates/core_engine/Cargo.toml"
    )
    assert "-Zmiri-strict-provenance" in run[0]["env"]["MIRIFLAGS"]


def test_kani_proves_the_crate_with_a_pinned_action_and_version() -> None:
    """The job runs the action at its v1.1 commit with an exact Kani version on the crate."""
    steps = _jobs()["kani"]["steps"]
    assert steps[0]["uses"].startswith("step-security/harden-runner@")
    kani = [step for step in steps if str(step.get("uses", "")).startswith("model-checking/")]
    assert [step["uses"] for step in kani] == [KANI_ACTION]
    assert re.fullmatch(r"\d+\.\d+\.\d+", kani[0]["with"]["kani-version"])
    assert kani[0]["with"]["working-directory"] == "crates/core_engine"


def test_every_property_has_a_kani_harness_and_a_sampled_test() -> None:
    """Each property function is proved by a harness and run by a unit test."""
    text = PROOFS.read_text(encoding="utf-8")
    properties = set(re.findall(r"^pub\(crate\) fn (\w+)\(", text, flags=re.M))
    assert len(properties) == 6
    harnesses = text[text.index("mod harnesses") : text.index("#[cfg(test)]")]
    tests = text[text.index("#[cfg(test)]") :]
    for name in properties:
        assert f"{name}(" in harnesses, name
        assert f"{name}(" in tests, name
    assert harnesses.count("#[kani::proof]") == 6


def test_the_proofs_module_exists_only_for_tests_and_kani() -> None:
    """The library compiles the module only under ``test`` or ``kani`` and declares that cfg."""
    lib = (CRATE / "src/lib.rs").read_text(encoding="utf-8")
    assert "#[cfg(any(test, kani))]\nmod proofs;" in lib
    with (CRATE / "Cargo.toml").open("rb") as handle:
        lints = tomllib.load(handle)["lints"]["rust"]
    assert "cfg(kani)" in lints["unexpected_cfgs"]["check-cfg"]


def test_no_call_takes_a_shared_and_a_mutable_pointer_to_one_buffer() -> None:
    """``x.as_ptr()`` and ``x.as_mut_ptr()`` in one statement leave the first pointer invalid."""
    sources = subprocess.run(
        ["git", "ls-files", "*.rs"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    offenders = []
    for source in sources:
        for number, line in enumerate((ROOT / source).read_text(encoding="utf-8").splitlines(), 1):
            for name in re.findall(r"\b(\w+)\.as_ptr\(\)", line):
                if f"{name}.as_mut_ptr()" in line:
                    offenders.append(f"{source}:{number}")
    assert offenders == []
