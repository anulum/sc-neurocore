# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the third-party wheel ISA scanner

"""Exercise both reporting policies on x86 objects assembled by the system compiler."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.isa_objects import (
    build_library,
    disassemble,
    incomplete_library,
    measure_scan,
    run_check,
)
from tools import scan_wheel_isa as scanner


def test_scan_disassembly_counts_clean(tmp_path: Path) -> None:
    """An object using only AVX2 has no wide operations or CPU feature queries."""
    text = disassemble(build_library(tmp_path / "libclean.so"))
    text.check_returncode()
    assert "%ymm0" in text.stdout
    assert scanner.scan_disassembly(text.stdout) == (0, 0)


def test_scan_disassembly_counts_dispatched(tmp_path: Path) -> None:
    """A feature query after wide instructions counts towards the same object."""
    text = disassemble(build_library(tmp_path / "libdispatch.so", wide=1, cpuid=True))
    text.check_returncode()
    assert scanner.scan_disassembly(text.stdout) == (2, 1)


def test_scan_disassembly_counts_unguarded(tmp_path: Path) -> None:
    """Count a line with multiple wide registers just once, and include the mask line."""
    text = disassemble(build_library(tmp_path / "libstatic.so", wide=1))
    text.check_returncode()
    assert scanner.scan_disassembly(text.stdout) == (2, 0)


def test_scan_disassembly_ignores_avx2_ymm() -> None:
    """Accept YMM operands in a final line with no terminator."""
    assert scanner.scan_disassembly("    vaddpd %ymm1,%ymm0,%ymm0") == (0, 0)


def test_library_scan_risk_levels(tmp_path: Path) -> None:
    """The risk label depends on both kinds of evidence for a single library."""
    path = tmp_path / "libx.so"
    assert scanner.scan_library(build_library(path, cpuid=True)).risk == "clean"
    assert scanner.scan_library(build_library(path, wide=1, cpuid=True)).risk == "dispatched"
    assert scanner.scan_library(build_library(path, wide=1)).risk == "unguarded"


def test_scan_library_parses_objdump(tmp_path: Path) -> None:
    """Compare the file API against full binutils output for each risk category."""
    library = tmp_path / "path with spaces.so"
    for width, query in [(0, False), (1, False), (17, True)]:
        build_library(library, wide=width, cpuid=query)
        text = disassemble(library)
        text.check_returncode()
        expected = scanner.scan_disassembly(text.stdout)
        assert expected == (2 * width, int(query))
        assert scanner.scan_library(library) == scanner.LibraryScan(library, *expected)


def test_scan_library_skips_unreadable(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Keep scanning after an invalid object and report the failed tool."""
    invalid = tmp_path / "libbroken.so"
    invalid.write_text("not an ELF object")
    assert scanner.scan_library(invalid) == scanner.LibraryScan(invalid, 0, 0)
    assert f"scan_wheel_isa: could not disassemble {invalid}" in capsys.readouterr().err


def test_late_failure_drops_counts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Even a failed tool that emitted both markers must contribute no evidence."""
    partial = incomplete_library(tmp_path)
    text = disassemble(partial)
    assert text.returncode != 0
    assert scanner.scan_disassembly(text.stdout) == (20, 1)
    valid = build_library(tmp_path / "libworking.so", wide=1)
    assert scanner.scan_library(partial) == scanner.LibraryScan(partial, 0, 0)
    assert scanner.scan(tmp_path) == [scanner.LibraryScan(valid, 2, 0)]
    assert capsys.readouterr().err.count(f"could not disassemble {partial}:") == 2


def test_discover_libraries_recurses_and_sorts(tmp_path: Path) -> None:
    """Include native extensions and their bundled libraries in path order."""
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg.libs").mkdir()
    extension = build_library(tmp_path / "pkg" / "_ext.cpython-314-x86_64-linux-gnu.so")
    bundled = build_library(tmp_path / "pkg.libs" / "libbundled-abc.so")
    (tmp_path / "notes.txt").write_text("no instructions")
    assert scanner.discover_libraries(tmp_path) == sorted([extension, bundled])


def test_scan_filters_to_avx512_carriers(tmp_path: Path) -> None:
    """Each library contributes only its own AVX-512 lines and feature checks."""
    build_library(tmp_path / "libclean.so")
    dispatch = build_library(tmp_path / "libdispatch.so", wide=2, cpuid=True)
    static = build_library(tmp_path / "libstatic.so", wide=2)
    assert scanner.scan(tmp_path) == [
        scanner.LibraryScan(dispatch, 4, 1),
        scanner.LibraryScan(static, 4, 0),
    ]


def test_main_reports_and_strict_fails_on_unguarded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The report is advisory unless the caller selects the strict policy."""
    build_library(tmp_path / "libstatic.so", wide=1)
    args = ["--root", str(tmp_path)]
    assert scanner.main(args) == 0
    expected = (
        "UNGUARDED   libstatic.so  (avx512=2, cpuid=0) — SIGILL risk on runners without AVX-512\n"
        "scan_wheel_isa: 1 librar(ies) with AVX-512 (1 unguarded, 0 dispatched)\n"
    )
    assert capsys.readouterr().out == expected
    assert scanner.main([*args, "--strict"]) == 1
    assert capsys.readouterr().out == expected


def test_main_dispatched_only_passes_strict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A library with detection remains advisory even with the strict option."""
    build_library(tmp_path / "libd.so", wide=3, cpuid=True)
    assert scanner.main(["--root", str(tmp_path), "--strict"]) == 0
    assert capsys.readouterr().out == (
        "dispatched  libd.so  (avx512=6, cpuid=1)\n"
        "scan_wheel_isa: 1 librar(ies) with AVX-512 (0 unguarded, 1 dispatched)\n"
    )


def test_main_missing_dir_is_noop(tmp_path: Path) -> None:
    """An absent optional environment has nothing to report."""
    assert scanner.main(["--root", str(tmp_path / "absent")]) == 0


def test_script_without_objdump(tmp_path: Path) -> None:
    """The command warns once and exits successfully if binutils is absent."""
    library = build_library(tmp_path / "libx.so", wide=1)
    result = run_check("scan_wheel_isa.py", tmp_path, no_objdump=True)
    result.check_returncode()
    assert f"scan_wheel_isa: could not disassemble {library}:" in result.stderr
    assert (
        result.stdout == "scan_wheel_isa: 0 librar(ies) with AVX-512 (0 unguarded, 0 dispatched)\n"
    )


def test_report_memory_does_not_follow_instruction_count(tmp_path: Path) -> None:
    """Count all lines including a trailing CPUID without retaining megabytes of text."""
    library = build_library(tmp_path / "libwide.so", wide=32768, cpuid=True)
    scan, peak = measure_scan(lambda: scanner.scan_library(library))
    assert scan == scanner.LibraryScan(library, 65536, 1)
    assert peak < 1024 * 1024
