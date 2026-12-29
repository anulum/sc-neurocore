# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Linux desktop distribution layout acceptance

"""Compare the prepared Linux delivery with its complete, sealed source runtime."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from sc_neurocore.studio.desktop import DesktopStartRefused
from sc_neurocore.studio.desktop.archive import create_bundle_archive
from sc_neurocore.studio.desktop.bundle import BundleManifest, create_bundle_manifest, verify_bundle
from tools.host_limits import time_limit

pytest_plugins = ["studio.desktop.tests.installation_fixtures"]
_RESOURCES = Path("runtime/lib/python3.14/site-packages/PySide6/Qt/resources")


@pytest.fixture
def release_workspace(tmp_path: Path) -> Iterator[Path]:
    """Remove each full runtime copy as soon as the corresponding test finishes.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory allocated by the current test run.

    Yields
    ------
    pathlib.Path
        Private workspace for full-size bundle and archive operations.
    """
    with tempfile.TemporaryDirectory(dir=tmp_path) as directory:
        yield Path(directory)


def test_release_archive_preserves_sources_and_round_trips(
    desktop_bundles: tuple[Path, Path], release_workspace: Path
) -> None:
    """Prepare a real runtime through the CLI and verify every extracted member.

    Parameters
    ----------
    desktop_bundles : tuple[pathlib.Path, pathlib.Path]
        Complete, externally supplied Linux desktop runtimes.
    release_workspace : pathlib.Path
        Private workspace for source custody, delivery and extraction.
    """
    source = release_workspace / "build input"
    shutil.copytree(desktop_bundles[0], source, symlinks=True)
    original = verify_bundle(source)
    locale = source / _RESOURCES / "locales"
    if locale.exists():
        locale.rename(release_workspace / "original locales")
    bootstrap = source / "install.sh"
    bootstrap.chmod(0o775)
    shared = release_workspace / "cache entry"
    os.link(bootstrap, shared)
    baseline = create_bundle_manifest(
        source, version=original.version, compatibility_key=original.compatibility_key
    )
    target = release_workspace / "preview.tar.gz"
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "sc_neurocore.studio.desktop.archive",
            "--prepare-release",
            str(source),
            str(target),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=time_limit(1800),
    )
    assert verify_bundle(source) == baseline and not locale.exists()
    assert shared.stat().st_mode & 0o777 == 0o775
    unpacked = release_workspace / "installed input"
    unpacked.mkdir(mode=0o700)
    subprocess.run(
        [
            "/bin/sh",
            "-c",
            'umask 022; exec tar -xzf "$1" --no-same-owner -C "$2"',
            "extract",
            str(target),
            str(unpacked),
        ],
        check=True,
        timeout=time_limit(600),
    )
    delivery = verify_bundle(unpacked)
    assert (delivery.version, delivery.compatibility_key) == (
        baseline.version,
        baseline.compatibility_key,
    )
    assert delivery.build_id != baseline.build_id and delivery.build_id in result.stdout
    released = {entry.path: entry for entry in delivery.entries}
    locales = released.pop((_RESOURCES / "locales").as_posix())
    assert (locales.kind, locales.mode, locales.value) == ("directory", 0o700, "")
    assert not any((unpacked / locales.path).iterdir())
    assert len(released) == len(baseline.entries)
    for entry in baseline.entries:
        actual = released[entry.path]
        expected_mode = entry.mode if entry.kind == "symlink" else entry.mode & ~0o022
        assert (actual.kind, actual.value, actual.mode) == (entry.kind, entry.value, expected_mode)
    again = create_bundle_archive(
        unpacked, release_workspace / "repeat.tar.gz", prepare_release=True
    )
    with target.open("rb") as stream:
        assert again.sha256 == hashlib.file_digest(stream, "sha256").hexdigest()
    assert again.build_id == delivery.build_id


@pytest.mark.parametrize("entry", ["resources", "locales"])
def test_release_archive_refuses_aliased_qt_layout(
    desktop_bundles: tuple[Path, Path], release_workspace: Path, entry: str
) -> None:
    """Refuse an ambiguous Qt layout before creating a distribution archive.

    Parameters
    ----------
    desktop_bundles : tuple[pathlib.Path, pathlib.Path]
        Real sealed desktop runtime pair.
    release_workspace : pathlib.Path
        Private input copy and proposed archive destination.
    entry : str
        Qt directory to represent by a valid internal link in the source seal.
    """
    source = release_workspace / "source"
    shutil.copytree(desktop_bundles[0], source, symlinks=True)
    original = verify_bundle(source)
    qt = source / _RESOURCES
    path = qt if entry == "resources" else qt / "locales"
    alternate = path.with_name(path.name + "-directory")
    if path.exists():
        path.rename(alternate)
    else:
        alternate.mkdir()
    path.symlink_to(alternate.name, target_is_directory=True)
    baseline = create_bundle_manifest(
        source, version=original.version, compatibility_key=original.compatibility_key
    )
    output = release_workspace / "refused.tar.gz"
    with pytest.raises(DesktopStartRefused, match="ordinary directories"):
        create_bundle_archive(source, output, prepare_release=True)
    assert not output.exists() and verify_bundle(source) == baseline


def _compact_source(root: Path, original: BundleManifest) -> int:
    """Seal the real source and encode the document in accepted compact JSON.

    Parameters
    ----------
    root : pathlib.Path
        Complete source bundle in the disposable test namespace.
    original : BundleManifest
        Version and data contract from the unmodified fixture.

    Returns
    -------
    int
        Number of UTF-8 bytes the installed reader will encounter.
    """
    create_bundle_manifest(
        root, version=original.version, compatibility_key=original.compatibility_key
    )
    path = root / "bundle.json"
    compact = json.dumps(json.loads(path.read_bytes()), separators=(",", ":")).encode()
    path.write_bytes(compact)
    return len(compact)


def test_release_archive_respects_the_installed_readers_manifest_limit(
    desktop_bundles: tuple[Path, Path], release_workspace: Path
) -> None:
    """Export near the real reader limit and refuse a layout that cannot fit.

    Parameters
    ----------
    desktop_bundles : tuple[pathlib.Path, pathlib.Path]
        Real verified Linux runtimes with the supported Qt layout.
    release_workspace : pathlib.Path
        Owned namespace for complete real source and extraction directories.
    """
    limit = 16_777_216
    source = release_workspace / "build"
    shutil.copytree(desktop_bundles[0], source, symlinks=True)
    original = verify_bundle(source)
    for entry in original.entries:
        if entry.kind != "symlink" and entry.mode & 0o022:
            (source / entry.path).chmod(entry.mode & ~0o022)
    locales = source / _RESOURCES / "locales"
    if locales.exists():
        locales.rename(release_workspace / "upstream locales")
    parents = [Path()]
    for _ in range(12):
        directory = parents[-1] / ("items-" + "a" * 180)
        (source / directory).mkdir()
        parents.append(directory)
    remaining = limit - _compact_source(source, original)
    empty_entry = {
        "path": "",
        "kind": "file",
        "mode": 0o644,
        "value": hashlib.sha256(b"").hexdigest(),
    }
    # Each additional row adds the fixed JSON fields, the ASCII path, and a comma.
    overhead = len(json.dumps(empty_entry, separators=(",", ":"))) + 1
    deepest = parents[-1]
    count = 0
    while remaining > overhead + len(str(deepest)) + 255:
        relative = deepest / f"item-{count}"
        (source / relative).touch()
        (source / relative).chmod(0o644)
        remaining -= overhead + len(str(relative))
        count += 1
    for parent in reversed(parents):
        prefix = "" if parent == Path() else parent.as_posix() + "/"
        characters = remaining - overhead - len(prefix)
        if 1 <= characters <= 255:
            final_entry = source / parent / ("z" * characters)
            final_entry.touch()
            final_entry.chmod(0o644)
            break
    assert _compact_source(source, original) == limit
    verify_bundle(source)
    target = release_workspace / "prepared.tar.gz"
    with pytest.raises(DesktopStartRefused, match="prepared desktop manifest exceeds"):
        create_bundle_archive(source, target, prepare_release=True)
    assert not target.exists()
    (source / deepest / "item-0").unlink()
    locales.mkdir(mode=0o755)
    translations = source / _RESOURCES.parent / "translations/qtwebengine_locales"
    translation = next(translations.glob("*.pak"))
    shutil.copyfile(translation, locales / translation.name)
    assert _compact_source(source, original) < limit
    prepared = create_bundle_archive(source, target, prepare_release=True)
    with tarfile.open(target) as archive:
        stream = archive.extractfile("bundle.json")
        assert stream is not None
        seal = stream.read()
        assert len(seal) <= limit and b"\n" not in seal
    extracted = release_workspace / "extracted"
    extracted.mkdir()
    subprocess.run(
        ["tar", "-xzf", str(target), "-C", str(extracted), "--same-permissions", "--no-same-owner"],
        check=True,
        timeout=time_limit(600),
    )
    assert verify_bundle(extracted).build_id == prepared.build_id
    unpacked_locales = extracted / _RESOURCES / "locales"
    assert unpacked_locales.stat().st_mode & 0o777 == 0o700
    assert (unpacked_locales / translation.name).read_bytes() == translation.read_bytes()
