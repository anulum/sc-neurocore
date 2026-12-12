# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Installed codec wheel workflow contracts

"""Check historical packet replay in the installed wheel test matrix."""

from __future__ import annotations

import shlex
from fnmatch import fnmatchcase
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/v3-wheels.yml"


@pytest.mark.parametrize(
    ("profile", "interpreter"), [("python", "$consumer"), ("native", "python")]
)
def test_wheel_replay_uses_the_accepted_interpreter_and_retains_both_reports(
    profile: str, interpreter: str
) -> None:
    """Require historical decoding and its matching evidence in every wheel test job."""
    job = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["test-wheels"]
    steps = job["steps"]
    (check,) = [step for step in steps if "installed_codec_acceptance.py" in step.get("run", "")]
    (upload,) = [
        step
        for step in steps
        if step.get("with", {}).get("name", "").startswith("installed-codecs-")
    ]
    assert steps.index(check) < steps.index(upload)
    assert "if" not in check and not check.get("continue-on-error")
    assert check["shell"] == "bash"
    commands = [
        shlex.split(line)
        for line in check["run"].replace("\\\n", " ").splitlines()
        if "installed_codec_" in line
    ]
    acceptance = f"$RUNNER_TEMP/codecs-{profile}.json"
    replay = f"$RUNNER_TEMP/codecs-{profile}-wire.json"
    (producer,) = [
        cmd for cmd in commands if "--profile" in cmd and cmd[cmd.index("--profile") + 1] == profile
    ]
    (reader,) = [
        cmd
        for cmd in commands
        if "$GITHUB_WORKSPACE/tools/installed_codec_wire.py" in cmd and acceptance in cmd
    ]
    assert producer[:3] == reader[:3] == [interpreter, "-I", "-B"]
    assert producer[3] == "$GITHUB_WORKSPACE/tools/installed_codec_acceptance.py"
    assert producer[producer.index("--output") + 1] == acceptance
    assert commands.index(producer) < commands.index(reader)
    assert reader[reader.index("--acceptance") + 1] == acceptance
    assert reader[reader.index("--output") + 1] == replay
    assert (
        upload["with"]["name"] == "installed-codecs-${{ matrix.os }}-py${{ matrix.python-version }}"
    )
    assert upload["uses"].startswith("actions/upload-artifact@")
    assert upload["with"]["if-no-files-found"] == "error"
    for report in (acceptance, replay):
        artifact_path = report.replace("$RUNNER_TEMP", "${{ runner.temp }}")
        assert fnmatchcase(artifact_path, upload["with"]["path"])
