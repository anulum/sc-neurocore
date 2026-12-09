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
the vendored ``rayon-core``, the cargo-fuzz packages, which build with the nightly fuzzing
toolchain only, and the crates in :data:`DEFERRED`, whose manifest bytes recorded evidence binds.

Usage: ``python tools/check_rust_msrv.py [--list]``
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
import subprocess
import sys
import tomllib

RunCommand = Callable[..., subprocess.CompletedProcess[str]]

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_PREFIXES = ("bridge/vendor/",)
#: Crates whose manifest bytes a recorded measurement binds. Adding rust-version would change those bytes and
#: invalidate the evidence, so the declaration joins with the crate's next re-measurement.
DEFERRED: dict[str, str] = {
    "crates/evo_substrate_core/Cargo.toml": (
        "benchmarks/results/bench_evo_substrate_multilang.json binds this manifest's bytes; rust-version joins "
        "the manifest when that benchmark is measured again"
    ),
}


def crates(root: Path = ROOT) -> list[tuple[str, str | None]]:
    """Return every tracked crate manifest that must declare a rust-version, with its value.

    Parameters
    ----------
    root : pathlib.Path
        The repository root.

    Returns
    -------
    list of tuple of (str, str or None)
        Each manifest path and its ``rust-version``, None when it declares none.
    """
    listed = subprocess.run(
        ["git", "ls-files", "--", "*Cargo.toml"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    found = []
    for manifest in sorted(listed):
        if manifest.startswith(EXCLUDED_PREFIXES):
            continue
        package = tomllib.loads((root / manifest).read_text(encoding="utf-8")).get("package")
        if package is None or package.get("metadata", {}).get("cargo-fuzz") or manifest in DEFERRED:
            continue
        found.append((manifest, package.get("rust-version")))
    return found


def main(
    argv: Sequence[str] | None = None, run: RunCommand = subprocess.run, root: Path = ROOT
) -> int:
    """Check every crate against its declared rust-version.

    Parameters
    ----------
    argv : sequence of str, optional
        ``--list`` prints the plan without building; ``sys.argv[1:]`` when omitted.
    run : callable
        Runs ``rustup`` and ``cargo``.
    root : pathlib.Path
        The repository root.

    Returns
    -------
    int
        0 when every crate declares a version and builds with it, 1 otherwise.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    plan = crates(root)
    for manifest, reason in DEFERRED.items():
        print(f"msrv: deferred {manifest}: {reason}")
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
        run(
            ["rustup", "toolchain", "install", version, "--profile", "minimal"],
            cwd=root,
            check=True,
        )
        for manifest in (manifest for manifest, declared in plan if declared == version):
            print(f"msrv: cargo +{version} check --locked --manifest-path {manifest}", flush=True)
            built = run(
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
