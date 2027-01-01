# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The documentation ratchet's baseline compiler is installed before it runs

"""Install the Rust toolchain that the documentation ratchet's baseline revision pins.

``tools.rust_doc_ratchet`` measures the baseline revision with the compiler that
revision pins, and it never installs one: the measurement runs with
``RUSTUP_AUTO_INSTALL=0``. A CI job installs the toolchain the checkout pins. When a
change moves ``engine/rust-toolchain.toml``, the baseline (the push's ``before``, the
pull request's base) pins the previous release, which the job does not have, and the
ratchet stops with "The Rust toolchain ... does not run here".

This tool resolves the same baseline the ratchet resolves
(:func:`tools.docstring_policy_git.baseline_commit`), reads the toolchain that
revision pins nearest to the measured manifest with the ratchet's own reader, and
installs it with ``rustup`` when it differs from the checkout's pin. When both pin the
same toolchain, or the baseline pins none, it installs nothing.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import os
from pathlib import Path, PurePosixPath
import subprocess
import tempfile

from tools.docstring_policy_git import baseline_commit, git_bytes
from tools.docstring_policy_scope import PolicyError
from tools.rust_toolchain_pin import (
    LEGACY_FILE,
    TOML_FILE,
    RustToolchainPinError,
    ToolchainPin,
    pinned_toolchain,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "engine/Cargo.toml"


def revision_pin(root: Path, revision: str, manifest: str = MANIFEST) -> ToolchainPin | None:
    """Return the toolchain one revision pins nearest to a manifest.

    The revision's toolchain files along the manifest's directories are written to an
    empty directory and read there by :func:`tools.rust_toolchain_pin.pinned_toolchain`,
    so the revision is read exactly as the ratchet reads its own source image.

    Parameters
    ----------
    root : Path
        Repository root.
    revision : str
        Commit whose pin is read.
    manifest : str, default=MANIFEST
        Repository-relative ``Cargo.toml`` of the measured crate.

    Returns
    -------
    ToolchainPin | None
        The revision's nearest pin; ``None`` when it pins none.
    """
    names = set(
        git_bytes(root, "ls-tree", "-r", "--name-only", "-z", revision).decode("utf-8").split("\0")
    )
    with tempfile.TemporaryDirectory() as image:
        directory = PurePosixPath(manifest).parent
        while True:
            for name in (LEGACY_FILE, TOML_FILE):
                source = (directory / name).as_posix()
                if source in names:
                    target = Path(image) / source
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(git_bytes(root, "show", f"{revision}:{source}"))
            if directory == PurePosixPath("."):
                break
            directory = directory.parent
        return pinned_toolchain(Path(image), manifest)


def install_command(channel: str) -> list[str]:
    """Return the ``rustup`` command that installs one toolchain for a measurement.

    Parameters
    ----------
    channel : str
        Toolchain name, as a pin states it.

    Returns
    -------
    list[str]
        A minimal-profile install that leaves rustup itself and the default alone.
    """
    return ["rustup", "toolchain", "install", channel, "--profile", "minimal", "--no-self-update"]


def main(
    argv: Sequence[str] | None = None,
    *,
    environment: Mapping[str, str] | None = None,
    run: Callable[[list[str]], int] | None = None,
) -> int:
    """Install the baseline revision's toolchain when the checkout pins another.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command-line arguments; ``None`` reads ``sys.argv``.
    environment : Mapping[str, str] | None, default=None
        Environment that selects the baseline; ``None`` uses ``os.environ``.
    run : Callable[[list[str]], int] | None, default=None
        Runs a command and returns its exit status; ``None`` runs it as a process.

    Returns
    -------
    int
        0 when the baseline's toolchain is present or installed, 1 when ``rustup``
        fails, 2 when the baseline or a pin cannot be read.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--manifest", default=MANIFEST)
    parser.add_argument(
        "--dry-run", action="store_true", help="print the install command instead of running it"
    )
    args = parser.parse_args(argv)
    root = args.repo.resolve()
    try:
        revision = baseline_commit(root, os.environ if environment is None else environment)
        current = pinned_toolchain(root, args.manifest)
        original = revision_pin(root, revision, args.manifest)
    except (PolicyError, RustToolchainPinError, UnicodeError) as error:
        print(f"error: {error}")
        return 2
    if original is None:
        print(f"Baseline {revision[:12]} pins no Rust toolchain; nothing to install.")
        return 0
    if current is not None and current.channel == original.channel:
        print(f"Baseline {revision[:12]} pins Rust {original.channel}, as the checkout does.")
        return 0
    command = install_command(original.channel)
    print(
        f"Baseline {revision[:12]} pins Rust {original.channel} ({original.source}); "
        f"the checkout pins {current.channel if current else 'none'}: " + " ".join(command)
    )
    if args.dry_run:
        return 0
    status = (run or (lambda words: subprocess.run(words, check=False).returncode))(command)
    return 0 if status == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
