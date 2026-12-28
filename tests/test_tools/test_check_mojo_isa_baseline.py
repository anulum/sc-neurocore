# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the Mojo ISA baseline

"""Run the ISA gate on native x86 objects without executing AVX-512 instructions."""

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
from tools import check_mojo_isa_baseline as gate


def test_scan_disassembly_clean_is_empty(tmp_path: Path) -> None:
    """AVX2 kernels stay within the pinned baseline."""
    text = disassemble(build_library(tmp_path / "libclean.so"))
    text.check_returncode()
    assert "%ymm0" in text.stdout
    assert gate.scan_disassembly(text.stdout) == []


def test_scan_disassembly_flags_opmask_and_zmm(tmp_path: Path) -> None:
    """Count an instruction using several ZMM registers once and keep the opmask."""
    library = build_library(tmp_path / "libwide.so", wide=1)
    text = disassemble(library)
    text.check_returncode()
    hits = gate.scan_disassembly(text.stdout)
    assert len(hits) == 2
    assert "%zmm0" in hits[0]
    assert "%k0" in hits[1]
    assert gate.scan_library(library) == hits


def test_scan_disassembly_ignores_avx2_ymm() -> None:
    """Accept a YMM instruction without a final newline."""
    assert gate.scan_disassembly("    vaddpd %ymm1,%ymm0,%ymm0") == []


def test_discover_libraries_recurses_filters_and_sorts(tmp_path: Path) -> None:
    """Discover libraries recursively while excluding extension modules and other files."""
    (tmp_path / "sub").mkdir()
    nested = build_library(tmp_path / "sub" / "libnested.so")
    first = build_library(tmp_path / "liba.so")
    build_library(tmp_path / "other.so")
    (tmp_path / "notes.txt").write_text("no instructions")
    assert gate.discover_libraries(tmp_path) == [first, nested]


def test_discover_libraries_excludes_pixi_toolchain(tmp_path: Path) -> None:
    """An installed debug library does not belong to the accelerator build."""
    tools = tmp_path / ".pixi" / "envs" / "default" / "lib"
    tools.mkdir(parents=True)
    build_library(tools / "libMojoLLDB.so", wide=1)
    kernel = build_library(tmp_path / "libcoba_lif.so")
    assert gate.discover_libraries(tmp_path) == [kernel]
    assert gate.check(tmp_path) == {}


def test_scan_library_skips_unreadable(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Report a broken ELF file without treating it as a baseline violation."""
    invalid = tmp_path / "libbroken.so"
    invalid.write_text("not an ELF object")
    assert gate.scan_library(invalid) == []
    assert f"check_mojo_isa_baseline: could not disassemble {invalid}" in capsys.readouterr().err


def test_check_maps_only_offenders(tmp_path: Path) -> None:
    """Retain every offending line for callers even when the command shows fewer."""
    build_library(tmp_path / "libclean.so")
    library = build_library(tmp_path / "libdrift.so", wide=6, cpuid=True)
    text = disassemble(library)
    text.check_returncode()
    expected = gate.scan_disassembly(text.stdout)
    assert len(expected) == 12
    assert gate.scan_library(library) == expected
    assert gate.check(tmp_path) == {library: expected}


def test_late_failure_drops_all_lines(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Reject partial evidence even after the first five displayable hits."""
    partial = incomplete_library(tmp_path)
    text = disassemble(partial)
    assert text.returncode != 0
    assert len(gate.scan_disassembly(text.stdout)) == 20
    assert gate.check(tmp_path) == {}
    assert gate.main(["--root", str(tmp_path)]) == 0
    errors = capsys.readouterr().err
    assert errors.count(f"could not disassemble {partial}:") == 2
    assert "ISA DRIFT" not in errors


def test_main_clean_tree_passes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Report the number of in-scope libraries when none drift."""
    build_library(tmp_path / "libclean.so")
    assert gate.main(["--root", str(tmp_path)]) == 0
    assert capsys.readouterr().out == (
        "check_mojo_isa_baseline: 1 Mojo librar(ies) within x86-64-v3 baseline\n"
    )


def test_main_drift_fails(tmp_path: Path) -> None:
    """Display the first five instructions of each offender, including guarded code."""
    libraries = [
        build_library(tmp_path / name, wide=7, cpuid=True) for name in ("liba.so", "libb.so")
    ]
    result = run_check("check_mojo_isa_baseline.py", tmp_path)
    assert result.returncode == 1
    assert result.stdout == ""
    messages = []
    for library in libraries:
        text = disassemble(library)
        text.check_returncode()
        hits = gate.scan_disassembly(text.stdout)
        messages.append(f"ISA DRIFT: {library} carries AVX-512 above the x86-64-v3 baseline:")
        messages.extend(f"    {line}" for line in hits[:5])
    messages.append(
        "Pin --target-cpu x86-64-v3 on every Mojo build path "
        "(see tools/build_accel_backends.py::_mojo_command)."
    )
    assert result.stderr == "\n".join(messages) + "\n"


def test_main_missing_tree_is_noop(tmp_path: Path) -> None:
    """A missing optional build directory is accepted."""
    assert gate.main(["--root", str(tmp_path / "absent")]) == 0


def test_main_empty_tree_is_noop(tmp_path: Path) -> None:
    """The gate accepts an accelerator tree before the first build."""
    assert gate.main(["--root", str(tmp_path)]) == 0


def test_script_without_objdump(tmp_path: Path) -> None:
    """Warn about a missing command without changing the gate's status."""
    library = build_library(tmp_path / "libx.so", wide=1)
    result = run_check("check_mojo_isa_baseline.py", tmp_path, no_objdump=True)
    result.check_returncode()
    assert f"check_mojo_isa_baseline: could not disassemble {library}:" in result.stderr
    assert "within x86-64-v3 baseline" in result.stdout


def test_gate_bounds_diagnostics(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Read the whole library while retaining only five lines for display."""
    build_library(tmp_path / "libdrift.so", wide=32768)
    status, peak = measure_scan(lambda: gate.main(["--root", str(tmp_path)]))
    assert status == 1
    assert len(capsys.readouterr().err.splitlines()) == 7
    assert peak < 1024 * 1024
