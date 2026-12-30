# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Every crate builds with the oldest Rust it declares in rust-version

"""Build every crate of the repository with exactly the Rust toolchain its ``rust-version`` names.

A crate's ``rust-version`` is the oldest Rust it promises to build with. The promise is kept only
while a build with exactly that toolchain passes, so this check installs each declared version and
runs ``cargo +VERSION check --locked`` on the crate. Every tracked crate must declare one, except
the vendored ``rayon-core``. Both cargo-fuzz packages take part in this ordinary stable build.
The separate instrumentation job still uses its pinned nightly toolchain.

Usage: ``python tools/check_rust_msrv.py [--list]``
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
VENDORED = "bridge/vendor/rayon-core/Cargo.toml"


def crates(root: Path = ROOT) -> list[tuple[str, str | None]]:
    """Return every tracked crate manifest that must declare a rust-version, with its value.

    Parameters
    ----------
    root : Path, default=ROOT
        The repository root.

    Returns
    -------
    list[tuple[str, str | None]]
        Each manifest path and its ``rust-version``, None when it declares none.
    """
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", "Cargo.toml", "*/Cargo.toml"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split("\0")
    found = []
    for manifest in sorted(listed):
        if not manifest or manifest == VENDORED:
            continue
        package = tomllib.loads((root / manifest).read_text(encoding="utf-8")).get("package")
        if package is None:
            continue
        found.append((manifest, package.get("rust-version")))
    return found


def main(argv: Sequence[str] | None = None, *, root: Path = ROOT) -> int:
    """Check every crate against its declared rust-version.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Use ``--list`` to print the plan without building. Defaults to the command line.
    root : Path, default=ROOT
        The repository root.

    Returns
    -------
    int
        0 when every crate declares a version and builds with it, 1 otherwise.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    plan = crates(root)
    if not plan:
        print("msrv: no tracked Rust packages found", file=sys.stderr)
        return 1
    missing = [manifest for manifest, version in plan if version is None]
    for manifest in missing:
        print(f"msrv: {manifest} declares no rust-version", file=sys.stderr)
    if missing:
        return 1
    if args == ["--list"]:
        for manifest, version in plan:
            print(f"{version} {manifest}")
        return 0
    failed = []
    for version in sorted({str(version) for _, version in plan}):
        subprocess.run(
            [
                "rustup",
                "toolchain",
                "install",
                version,
                "--profile",
                "minimal",
                "--no-update",
                "--no-self-update",
            ],
            cwd=root,
            check=True,
        )
        for manifest in (manifest for manifest, declared in plan if declared == version):
            print(f"msrv: cargo +{version} check --locked --manifest-path {manifest}", flush=True)
            built = subprocess.run(
                ["cargo", f"+{version}", "check", "--locked", "--manifest-path", manifest],
                cwd=root,
                check=False,
            )
            if built.returncode != 0:
                failed.append(f"{manifest} (rust-version {version})")
    for crate in failed:
        print(f"msrv: does not build with its declared rust-version: {crate}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
