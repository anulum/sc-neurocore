# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Third-party wheel ISA report-only scanner
"""Report third-party native wheels that carry unguarded AVX-512 (a SIGILL risk).

``tools/check_mojo_isa_baseline.py`` gates *our* Mojo kernels. This sibling scans the
*installed third-party* native ``.so`` in a CI environment (numpy, gdstk, klayout, orjson…)
and flags any library that emits AVX-512 register use **without** a runtime CPU-feature
check. GitHub-hosted ``ubuntu-latest`` runners are a heterogeneous CPU fleet: a wheel built
with a fixed AVX-512 target (no ``cpuid`` dispatch) links and imports fine on an AVX-512
build host and on many runners, then raises ``SIGILL`` (exit 132) the moment it lands on a
runner whose CPU lacks AVX-512F — an intermittent "runner lottery" red that leaves no test
output. This scanner surfaces the risky wheel **at pin time** instead of in a red matrix.

The scanner reads objdump one line at a time and keeps only counts. If objdump fails,
it warns and drops all counts from that library. The report is advisory by default.

* AVX-512 registers present **and** no ``cpuid`` in the object  → ``unguarded`` (SIGILL risk):
  the scanner cannot see any local CPU check for the wide instructions.
* AVX-512 registers present **and** ``cpuid`` present            → ``dispatched`` (informational):
  the object contains a CPU query, which may be unrelated to these instructions.
* no AVX-512 registers                                            → clean (not reported).

``cpuid`` presence does not *prove* the specific AVX-512 block is guarded, so ``dispatched``
is advisory. ``unguarded`` is the actionable finding. Pass ``--strict`` to exit non-zero when
any ``unguarded`` library is found (for use as a pinning gate).

    python tools/scan_wheel_isa.py --root .venv/lib/python3.14/site-packages
    python tools/scan_wheel_isa.py --root DIR --strict
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.isa_disassembly import disassembly_lines, uses_avx512

_CPUID_MARKER = re.compile(r"\bcpuid\b")


@dataclass(frozen=True)
class LibraryScan:
    """AVX-512 / cpuid evidence for one shared object."""

    library: Path
    avx512_hits: int
    cpuid_hits: int

    @property
    def risk(self) -> str:
        """``unguarded`` (AVX-512, no cpuid), ``dispatched`` (AVX-512 + cpuid) or ``clean``."""
        if self.avx512_hits == 0:
            return "clean"
        return "dispatched" if self.cpuid_hits > 0 else "unguarded"


def _counts(lines: Iterable[str]) -> tuple[int, int]:
    """Count lines with wide registers and lines with CPU feature queries."""
    avx512 = 0
    cpuid = 0
    for line in lines:
        if uses_avx512(line):
            avx512 += 1
        if "cpuid" in line and _CPUID_MARKER.search(line):
            cpuid += 1
    return avx512, cpuid


def scan_disassembly(text: str) -> tuple[int, int]:
    """Return AVX-512 and CPUID line counts for an existing disassembly."""
    return _counts(text.splitlines())


def scan_library(library: Path) -> LibraryScan:
    """Count evidence as objdump emits each line, retaining only two counters.

    Parameters
    ----------
    library : Path
        Native library to inspect.

    Returns
    -------
    LibraryScan
        The completed counts. Warn and return two zeros if objdump fails,
        including when it fails after emitting valid instructions.
    """
    try:
        avx512, cpuid = _counts(disassembly_lines(library))
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"scan_wheel_isa: could not disassemble {library}: {exc}", file=sys.stderr)
        return LibraryScan(library=library, avx512_hits=0, cpuid_hits=0)
    return LibraryScan(library=library, avx512_hits=avx512, cpuid_hits=cpuid)


def discover_libraries(root: Path) -> list[Path]:
    """Return every native ``*.so`` under ``root`` in stable order.

    Third-party extensions are named for their module (``orjson.cpython-…so``,
    ``_multiarray_umath.…so``) and their bundled shared libraries live in ``*.libs`` siblings,
    so the whole tree is walked rather than matching a ``lib`` prefix.
    """
    return sorted(root.rglob("*.so"))


def scan(root: Path) -> list[LibraryScan]:
    """Scan every native library under ``root`` and return only the AVX-512-carrying ones."""
    findings = [scan_library(library) for library in discover_libraries(root)]
    return [finding for finding in findings if finding.avx512_hits > 0]


def main(argv: Sequence[str] | None = None) -> int:
    """Report the AVX-512-carrying native libraries under a directory.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command-line arguments; the process arguments by default.

    Returns
    -------
    int
        1 when ``--strict`` is given and an unguarded library is found, otherwise 0,
        including when the directory does not exist.
    """
    parser = argparse.ArgumentParser(
        description="Report third-party native wheels carrying unguarded AVX-512 (SIGILL risk)."
    )
    parser.add_argument(
        "--root", type=Path, required=True, help="Directory to scan (e.g. a venv site-packages)."
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero when any unguarded AVX-512 library is found.",
    )
    args = parser.parse_args(argv)

    if not args.root.is_dir():
        print(f"scan_wheel_isa: no directory at {args.root}", file=sys.stderr)
        return 0

    findings = scan(args.root)
    unguarded = [f for f in findings if f.risk == "unguarded"]
    dispatched = [f for f in findings if f.risk == "dispatched"]

    for finding in sorted(dispatched, key=lambda f: f.library.as_posix()):
        rel = finding.library.relative_to(args.root)
        print(f"dispatched  {rel}  (avx512={finding.avx512_hits}, cpuid={finding.cpuid_hits})")
    for finding in sorted(unguarded, key=lambda f: f.library.as_posix()):
        rel = finding.library.relative_to(args.root)
        print(
            f"UNGUARDED   {rel}  (avx512={finding.avx512_hits}, cpuid=0) — SIGILL risk on "
            "runners without AVX-512"
        )

    print(
        f"scan_wheel_isa: {len(findings)} librar(ies) with AVX-512 "
        f"({len(unguarded)} unguarded, {len(dispatched)} dispatched)"
    )
    if unguarded and args.strict:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
