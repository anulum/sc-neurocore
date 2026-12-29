# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Composition of a complete bundle from the assembled runtime

"""Compose bundles from the real assembled runtime through the public command."""

from __future__ import annotations

import json
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from sc_neurocore.studio.desktop.bundle import verify_bundle
from tools.compose_studio_bundle import compose_bundle
from tools.host_limits import time_limit

pytest_plugins = ["studio.desktop.tests.installation_fixtures"]

_KEY = "5" * 64
_DESKTOP = Path(__file__).resolve().parents[3] / "src/sc_neurocore/studio/desktop"


def _compose(
    runtime: Path, assembly: Path, output: Path, *, version: str = "4.0.0+composed"
) -> subprocess.CompletedProcess[str]:
    """Run the public command in a process of its own."""
    return subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "tools.compose_studio_bundle",
            *("--runtime", str(runtime), "--assembly", str(assembly), "--output", str(output)),
            *("--version", version, "--compatibility-key", _KEY),
        ],
        capture_output=True,
        text=True,
        timeout=time_limit(1800),
    )


def test_a_composed_bundle_holds_the_runtime_with_its_own_bootstrap_and_icon(
    assembled_runtime: tuple[Path, Path], tmp_path: Path
) -> None:
    """Seal the complete payload that the runtime's own package describes.

    Parameters
    ----------
    assembled_runtime : tuple[pathlib.Path, pathlib.Path]
        Assembled interpreter prefix and the receipt of its assembly.
    tmp_path : pathlib.Path
        Parent of the new bundle, removed after the test.
    """
    runtime, assembly = assembled_runtime
    output = tmp_path / "bundle with spaces"
    try:
        result = _compose(runtime, assembly, output)

        assert result.returncode == 0, result.stdout + result.stderr
        manifest = verify_bundle(output)
        assert result.stdout == f"Sealed SNN Studio 4.0.0+composed ({manifest.build_id}).\n"
        assert manifest.compatibility_key == _KEY
        assert (output / "install.sh").read_bytes() == (_DESKTOP / "install.sh").read_bytes()
        assert stat.S_IMODE((output / "install.sh").stat().st_mode) == 0o755
        icon = output / "share/icons/snn-studio.svg"
        assert icon.read_bytes() == (_DESKTOP / "icon.svg").read_bytes()
        copied = {
            entry.path.removeprefix("runtime/"): entry.kind
            for entry in manifest.entries
            if entry.path.startswith("runtime/")
        }
        assert copied == {
            path.relative_to(runtime).as_posix(): (
                "symlink" if path.is_symlink() else "directory" if path.is_dir() else "file"
            )
            for path in runtime.rglob("*")
        } | {"lib/python3.14/site-packages/PySide6/Qt/resources/locales": "directory"}
        assert set(copied.values()) == {"directory", "file", "symlink"}
        assert {entry.path for entry in manifest.entries if "runtime/" not in entry.path} == {
            "install.sh",
            "runtime",
            "share",
            "share/icons",
            "share/icons/snn-studio.svg",
        }
    finally:
        shutil.rmtree(output, ignore_errors=True)


@pytest.mark.parametrize(
    "change",
    [
        {"state": "planned"},
        {"schema_version": "studio.desktop.runtime-assembly.v1"},
        {"runtime": "/another/runtime"},
        None,
    ],
    ids=["planned-only", "other-schema", "other-runtime", "not-an-object"],
)
def test_a_runtime_without_its_completed_assembly_is_not_composed(
    assembled_runtime: tuple[Path, Path], tmp_path: Path, change: dict[str, str] | None
) -> None:
    """Refuse a receipt that is not the completed assembly of the given runtime.

    Parameters
    ----------
    assembled_runtime : tuple[pathlib.Path, pathlib.Path]
        Assembled interpreter prefix and the receipt that is altered in a copy.
    tmp_path : pathlib.Path
        Place of the altered receipt and of the bundle that must not appear.
    change : dict of str to str or None
        Fields of the receipt that differ, or None for a document that is a list.
    """
    runtime, assembly = assembled_runtime
    receipt = json.loads(assembly.read_bytes())
    altered = tmp_path / "result.json"
    altered.write_text(json.dumps([receipt] if change is None else {**receipt, **change}))
    output = tmp_path / "bundle"

    with pytest.raises(ValueError, match="does not record a completed assembly of this runtime"):
        compose_bundle(runtime, altered, output, version="4.0.0", compatibility_key=_KEY)

    assert not output.exists()


def test_a_bundle_is_not_written_into_the_runtime_or_over_a_directory(
    assembled_runtime: tuple[Path, Path], tmp_path: Path
) -> None:
    """Keep the assembled runtime and an existing directory as they are.

    Parameters
    ----------
    assembled_runtime : tuple[pathlib.Path, pathlib.Path]
        Assembled interpreter prefix and the receipt of its assembly.
    tmp_path : pathlib.Path
        Parent of a directory that another owner has filled.
    """
    runtime, assembly = assembled_runtime
    try:
        inside = _compose(runtime, assembly, runtime / "bundle")
        assert inside.returncode == 1
        assert inside.stderr == "The bundle must be written outside the assembled runtime.\n"
        assert not (runtime / "bundle").exists()
    finally:
        shutil.rmtree(runtime / "bundle", ignore_errors=True)

    existing = tmp_path / "bundle"
    existing.mkdir()
    (existing / "notes.txt").write_bytes(b"kept")
    over = _compose(runtime, assembly, existing)
    assert over.returncode == 1 and "File exists" in over.stderr
    assert "Traceback" not in over.stderr
    assert [(path.name, path.read_bytes()) for path in existing.iterdir()] == [
        ("notes.txt", b"kept")
    ]


def test_a_refused_version_leaves_an_unsealed_bundle(
    assembled_runtime: tuple[Path, Path], tmp_path: Path
) -> None:
    """Report the bundle contract's own refusal and seal nothing.

    Parameters
    ----------
    assembled_runtime : tuple[pathlib.Path, pathlib.Path]
        Assembled interpreter prefix and the receipt of its assembly.
    tmp_path : pathlib.Path
        Parent of the output, removed after the test.
    """
    runtime, assembly = assembled_runtime
    output = tmp_path / "bundle"
    try:
        result = _compose(runtime, assembly, output, version="not a version")

        assert result.returncode == 1 and result.stdout == ""
        assert result.stderr == (
            "The desktop bundle version or compatibility identity is invalid.\n"
        )
        assert (output / "install.sh").is_file() and not (output / "bundle.json").exists()
    finally:
        shutil.rmtree(output, ignore_errors=True)
