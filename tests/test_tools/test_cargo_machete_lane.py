# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Every crate is scanned for unused dependencies; reviewed findings carry their reason

"""The engine workflow scans every crate with cargo-machete, and each reviewed finding says why it stays.

Unused-dependency findings are reviewed, never removed automatically. A dependency that stays after
review is listed under ``[package.metadata.cargo-machete] ignored`` with a comment above the table
that gives the reason. The lane covers every tracked crate except the vendored ``rayon-core``.
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import tomllib

import yaml

ROOT = Path(__file__).resolve().parents[2]
COMMAND = re.compile(r"^cargo machete --with-metadata((?: [\w./-]+)+)$")


def _lane() -> tuple[list[str], list[str]]:
    """Return the scanned paths and the run commands of the engine lint job.

    Returns
    -------
    tuple of (list of str, list of str)
        The paths cargo-machete scans and every run command of the job.
    """
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/v3-engine.yml").read_text(encoding="utf-8")
    )
    runs = [step.get("run", "") for step in workflow["jobs"]["rust-lint"]["steps"]]
    scans = [COMMAND.match(run.strip()) for run in runs]
    matched = [scan for scan in scans if scan]
    assert len(matched) == 1
    return matched[0].group(1).split(), runs


def test_the_lane_installs_a_pinned_cargo_machete_and_scans_with_metadata() -> None:
    """The tool is installed at a pinned version with its lock."""
    _, runs = _lane()
    assert any(
        re.fullmatch(r"cargo install cargo-machete --version \d+\.\d+\.\d+ --locked", run.strip())
        for run in runs
    )


def test_every_crate_but_the_vendored_one_is_scanned() -> None:
    """Each tracked package manifest lies under a scanned path, except bridge/vendor and the workspace root."""
    paths, _ = _lane()
    manifests = subprocess.run(
        ["git", "ls-files", "--", "*Cargo.toml"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    for manifest in manifests:
        if manifest == "Cargo.toml" or manifest.startswith("bridge/vendor/"):
            continue
        assert any(manifest.startswith(f"{path}/") for path in paths), manifest


def test_every_reviewed_finding_states_its_reason() -> None:
    """An ignored dependency is listed under a commented cargo-machete table of a manifest that declares it."""
    manifests = subprocess.run(
        ["git", "ls-files", "--", "*Cargo.toml"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    reviewed = 0
    for manifest in manifests:
        text = (ROOT / manifest).read_text(encoding="utf-8")
        if "[package.metadata.cargo-machete]" not in text:
            continue
        reviewed += 1
        assert re.search(r"(?:^# .+\n)+\[package\.metadata\.cargo-machete\]", text, flags=re.M), (
            manifest
        )
        data = tomllib.loads(text)
        declared = set(data.get("dependencies", {})) | set(data.get("dev-dependencies", {}))
        ignored = data["package"]["metadata"]["cargo-machete"]["ignored"]
        assert ignored and set(ignored) <= declared, manifest
    assert reviewed >= 2
