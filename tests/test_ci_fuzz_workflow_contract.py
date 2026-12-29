# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — fuzz workflow target list, receipts, crash collection and upload

"""The fuzz workflow runs every cargo-fuzz target and records structured receipts.

The fuzz step loops over the targets of ``engine/fuzz/Cargo.toml``. A crash in one target must
not stop the later targets: the step runs them all, writes a JSON receipt per target, names
every crashing target and fails at the end. Receipts are uploaded unconditionally with the
repository's pinned ``upload-artifact`` action without retaining any corpus, and on failure
reproducers under ``engine/fuzz/artifacts/`` are uploaded. The step script itself is run here,
under the ``bash -e`` that GitHub Actions uses for a ``run`` step without a ``shell``, with a
stand-in ``cargo`` on ``PATH``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tomllib
from typing import Any, cast

import pytest
import yaml
from tools.host_limits import time_limit

_ROOT = Path(__file__).resolve().parents[1]
_WORKFLOW = _ROOT / ".github" / "workflows" / "fuzz.yml"
_FUZZ_MANIFEST = _ROOT / "engine" / "fuzz" / "Cargo.toml"
_CHECKOUT_PIN = "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1"
_UPLOAD_PIN = "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9"
_FUZZ_STEP = "Fuzz the IR parser, printer round-trip, bitstream and sparse matrix"
_ISO_UTC = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

_FAKE_CARGO = """#!/usr/bin/env bash
# Record the target of "cargo +toolchain fuzz run <target> ..." and fail for the chosen ones.
echo "$4" >> "$FAKE_CARGO_LOG"
for crashing in $FAKE_CARGO_CRASH; do
  if [[ "$4" == "$crashing" ]]; then
    mkdir -p "fuzz/artifacts/$4"
    printf 'crash' > "fuzz/artifacts/$4/crash-deadbeef"
    exit 77
  fi
done
exit 0
"""


def _steps() -> list[dict[str, Any]]:
    """Return the steps of the workflow's single job."""
    workflow = cast(dict[str, Any], yaml.safe_load(_WORKFLOW.read_text(encoding="utf-8")))
    jobs = cast(dict[str, dict[str, Any]], workflow["jobs"])
    assert len(jobs) == 1
    (job,) = jobs.values()
    return cast(list[dict[str, Any]], job["steps"])


def _step(name: str) -> dict[str, Any]:
    """Return the workflow step with the given name."""
    matches = [step for step in _steps() if step.get("name") == name]
    assert len(matches) == 1, name
    return matches[0]


def _manifest_targets() -> list[str]:
    """Return the cargo-fuzz binary names declared in the fuzz manifest, in order."""
    manifest = tomllib.loads(_FUZZ_MANIFEST.read_text(encoding="utf-8"))
    return [cast(str, entry["name"]) for entry in manifest["bin"]]


def _loop_targets(script: str) -> list[str]:
    """Return the targets of the fuzz step's ``for target in ...; do`` loop."""
    found = re.search(r"for target in ([^;]+); do", script)
    assert found is not None
    return found.group(1).split()


def _run_fuzz_step(tmp_path: Path, crashing: list[str]) -> tuple[int, list[str], str]:
    """Run the fuzz step script with a stand-in cargo; return its rc, the targets run, its output."""
    step = _step(_FUZZ_STEP)
    assert "shell" not in step
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    cargo = bin_dir / "cargo"
    cargo.write_text(_FAKE_CARGO, encoding="utf-8")
    cargo.chmod(0o755)
    script = tmp_path / "step.sh"
    script.write_text(cast(str, step["run"]), encoding="utf-8")
    log = tmp_path / "cargo.log"
    bash = shutil.which("bash")
    assert bash is not None
    env = {
        **os.environ,
        "PATH": os.pathsep.join([str(bin_dir), os.environ.get("PATH", "")]),
        "MAX_TOTAL_TIME": "1",
        "FAKE_CARGO_LOG": str(log),
        "FAKE_CARGO_CRASH": " ".join(crashing),
    }
    done = subprocess.run(
        [bash, "-e", str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=time_limit(600),
        check=False,
    )
    ran = log.read_text(encoding="utf-8").split() if log.exists() else []
    return done.returncode, ran, done.stdout + done.stderr


def _read_receipts(tmp_path: Path) -> dict[str, dict[str, Any]]:
    """Load every per-target JSON receipt written by the fuzz step."""
    receipt_dir = tmp_path / "fuzz" / "receipts"
    assert receipt_dir.is_dir()
    return {
        path.stem: cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
        for path in sorted(receipt_dir.glob("*.json"))
    }


def test_checkout_disables_persisted_credentials() -> None:
    """The checkout step disables persisted git credentials before running nightly fuzz tools."""
    checkouts = [step for step in _steps() if step.get("uses") == _CHECKOUT_PIN]
    assert len(checkouts) == 1
    assert cast(dict[str, Any], checkouts[0].get("with", {})).get("persist-credentials") is False


def test_loop_runs_exactly_the_manifest_targets() -> None:
    """The workflow loop lists the fuzz manifest's binaries, no more and no fewer."""
    assert _loop_targets(cast(str, _step(_FUZZ_STEP)["run"])) == _manifest_targets()


def test_every_target_passing_makes_the_step_pass(tmp_path: Path) -> None:
    """With no crash the step runs every target once, writes passing receipts and exits 0."""
    rc, ran, _ = _run_fuzz_step(tmp_path, crashing=[])
    assert rc == 0
    assert ran == _manifest_targets()
    receipts = _read_receipts(tmp_path)
    assert sorted(receipts) == sorted(_manifest_targets())
    for target, receipt in receipts.items():
        assert receipt["schema_version"] == 1
        assert receipt["target"] == target
        assert receipt["toolchain"] == "nightly-2026-12-06"
        assert receipt["max_total_time_seconds"] == 1
        assert receipt["max_len_bytes"] == 8192
        assert _ISO_UTC.match(cast(str, receipt["started_utc"]))
        assert _ISO_UTC.match(cast(str, receipt["finished_utc"]))
        assert isinstance(receipt["elapsed_seconds"], int) and receipt["elapsed_seconds"] >= 0
        assert receipt["exit_code"] == 0
        assert receipt["status"] == "passed"
        assert receipt["artifact_count"] == 0


@pytest.mark.parametrize("crashing", [["parse_ir"], ["bitstream"], ["roundtrip_ir", "csr_matrix"]])
def test_a_crash_does_not_stop_the_later_targets(tmp_path: Path, crashing: list[str]) -> None:
    """A crashing target leaves later targets running, records all receipts and names each crash."""
    rc, ran, output = _run_fuzz_step(tmp_path, crashing=crashing)
    assert rc != 0
    assert ran == _manifest_targets()
    for target in crashing:
        assert f"::error::fuzz target {target} found a crash" in output
    assert f"::error::crashing fuzz targets: {' '.join(crashing)}" in output
    receipts = _read_receipts(tmp_path)
    assert sorted(receipts) == sorted(_manifest_targets())
    for target, receipt in receipts.items():
        if target in crashing:
            assert receipt["status"] == "failed"
            assert receipt["exit_code"] == 77
            assert receipt["artifact_count"] == 1
        else:
            assert receipt["status"] == "passed"
            assert receipt["exit_code"] == 0
            assert receipt["artifact_count"] == 0


@pytest.mark.parametrize("budget", ["300; rm -rf x", "0", "007", "-5", ""])
def test_an_invalid_time_budget_is_refused_before_fuzzing(tmp_path: Path, budget: str) -> None:
    """Non-numeric, zero or leading-zero budgets fail before any target runs or receipt writes."""
    step = _step(_FUZZ_STEP)
    script = tmp_path / "step.sh"
    script.write_text(cast(str, step["run"]), encoding="utf-8")
    bash = shutil.which("bash")
    assert bash is not None
    done = subprocess.run(
        [bash, "-e", str(script)],
        cwd=tmp_path,
        env={**os.environ, "MAX_TOTAL_TIME": budget},
        capture_output=True,
        text=True,
        timeout=time_limit(600),
        check=False,
    )
    assert done.returncode != 0
    assert "::group::fuzz" not in done.stdout
    assert not (tmp_path / "fuzz" / "receipts").exists()


def test_reproducers_are_uploaded_on_failure_with_the_pinned_action() -> None:
    """On failure the crash artifacts are uploaded by the repository's pinned upload-artifact."""
    names = [step.get("name") for step in _steps()]
    upload = _step("Upload crash reproducers")
    assert names.index("Upload crash reproducers") > names.index(_FUZZ_STEP)
    assert upload["if"] == "failure()"
    assert upload["uses"] == _UPLOAD_PIN
    assert upload["with"]["path"] == "engine/fuzz/artifacts/"
    assert upload["with"]["if-no-files-found"] == "warn"
    assert upload["with"]["name"] == "fuzz-crash-reproducers"


def test_receipts_are_uploaded_unconditionally_without_corpus() -> None:
    """Per-target execution receipts are always uploaded by the pinned action with no corpus."""
    names = [step.get("name") for step in _steps()]
    upload = _step("Upload fuzz run receipts")
    assert names.index("Upload fuzz run receipts") > names.index(_FUZZ_STEP)
    assert upload["if"] == "always()"
    assert upload["uses"] == _UPLOAD_PIN
    assert upload["with"]["name"] == "fuzz-run-receipts"
    assert upload["with"]["path"] == "engine/fuzz/receipts/"
    assert upload["with"]["if-no-files-found"] == "warn"
    assert upload["with"]["retention-days"] == 90
    assert "corpus" not in " ".join(str(value) for value in upload["with"].values()).lower()
