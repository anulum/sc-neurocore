# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Run every documentation example of the package as a doctest

"""Run every ``>>>`` example in the tracked package sources as a doctest.

The modules are found, not listed: every tracked ``src/**/*.py`` file with a doctest prompt is
passed to ``pytest --doctest-modules``, so a new example runs from the commit that adds it. An
example is fixed, not skipped. The one exception is an example that needs an optional framework
the CI environment does not install; it is named in :data:`OPTIONAL_FRAMEWORK_EXAMPLES` with the
framework, and any other ``+SKIP`` fails the run.

Usage: ``python tools/run_doctests.py``
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROMPT = re.compile(r"^\s*>>> ", flags=re.M)
SKIP = re.compile(r"doctest:\s*\+SKIP")
#: Examples that need an optional framework the CI environment does not install, by module.
OPTIONAL_FRAMEWORK_EXAMPLES: dict[str, str] = {
    "src/sc_neurocore/layers/jax_dense_layer.py": "jax",
}


def example_modules(root: Path = ROOT) -> list[str]:
    """Return every tracked package module that holds a doctest example.

    Parameters
    ----------
    root : Path, default=ROOT
        The repository root.

    Returns
    -------
    list[str]
        Repository-relative paths, sorted.
    """
    tracked = subprocess.run(
        ["git", "ls-files", "-z", "--", "src/*.py"],
        cwd=root,
        check=True,
        capture_output=True,
    ).stdout.decode("utf-8")
    return sorted(
        path
        for path in tracked.split("\0")
        if path and PROMPT.search((root / path).read_text(encoding="utf-8"))
    )


def unexplained_skips(modules: Sequence[str], root: Path = ROOT) -> list[str]:
    """Return the modules that skip an example without a named optional framework.

    Parameters
    ----------
    modules : Sequence[str]
        The example modules.
    root : Path, default=ROOT
        The repository root.

    Returns
    -------
    list[str]
        Modules with ``+SKIP`` that :data:`OPTIONAL_FRAMEWORK_EXAMPLES` does not name.
    """
    return [
        path
        for path in modules
        if SKIP.search((root / path).read_text(encoding="utf-8"))
        and path not in OPTIONAL_FRAMEWORK_EXAMPLES
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the examples.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Extra pytest arguments; ``sys.argv[1:]`` when omitted.

    Returns
    -------
    int
        pytest's exit status, or 1 when there is no example or an unexplained skip.
    """
    extra = list(sys.argv[1:] if argv is None else argv)
    modules = example_modules()
    if not modules:
        print("doctests: no example module found", file=sys.stderr)
        return 1
    skips = unexplained_skips(modules)
    for path in skips:
        print(
            f"doctests: {path} skips an example without a named optional framework", file=sys.stderr
        )
    if skips:
        return 1
    command = [
        sys.executable,
        "-m",
        "pytest",
        "--doctest-modules",
        "--noconftest",
        "-p",
        "no:cacheprovider",
        "-o",
        "addopts=",
        "-q",
        *extra,
        *modules,
    ]
    return subprocess.run(command, cwd=ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
