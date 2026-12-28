# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Native ISA test objects

"""Build x86 shared objects for the ISA checks without executing their instructions."""

from __future__ import annotations

import os
import subprocess
import sys
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from tools.host_limits import time_limit

TOOLS = Path(__file__).resolve().parents[1] / "tools"
T = TypeVar("T")


def build_library(library: Path, *, vectors: int = 1, wide: int = 0, cpuid: bool = False) -> Path:
    """Assemble an ELF library with independent AVX2, AVX-512 and feature checks.

    Parameters
    ----------
    library : Path
        Output path for the linked library.
    vectors : int, default=1
        Number of AVX2 operations.
    wide : int, default=0
        Number of pairs of wide and mask instructions.
    cpuid : bool, default=False
        Append a CPU feature query after all vector instructions.

    Returns
    -------
    Path
        The path to the assembled library.
    """
    source = f"""
.text
.globl vector_add
.type vector_add, @function
vector_add:
    .rept {vectors}
    vaddpd %ymm1,%ymm0,%ymm0
    .endr
    .rept {wide}
    vaddpd %zmm1,%zmm0,%zmm0
    kmovw %k0,%eax
    .endr
    .if {int(cpuid)}
    push %rbx
    xor %eax,%eax
    cpuid
    pop %rbx
    .endif
    ret
.size vector_add,.-vector_add
.section .note.GNU-stack,"",@progbits
"""
    subprocess.run(
        ["gcc", "-shared", "-nostdlib", "-x", "assembler", "-o", str(library), "-"],
        input=source,
        text=True,
        check=True,
        timeout=time_limit(20),
    )
    return library


def incomplete_library(root: Path) -> Path:
    """Follow valid wide instructions with a truncated member in a native archive."""
    valid = build_library(root / "first.o", wide=10, cpuid=True)
    truncated = root / "truncated.o"
    truncated.write_bytes(valid.read_bytes()[:12])
    library = root / "libpartial.so"
    subprocess.run(
        ["ar", "rc", str(library), str(valid), str(truncated)], check=True, timeout=time_limit(20)
    )
    return library


def disassemble(library: Path) -> subprocess.CompletedProcess[str]:
    """Read the reference text and exit status of a small assembled control."""
    return subprocess.run(
        ["objdump", "-d", str(library)],
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(20),
    )


def run_check(
    tool: str, root: Path, *, no_objdump: bool = False
) -> subprocess.CompletedProcess[str]:
    """Run the actual script outside the checkout with no import path overrides."""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    if no_objdump:
        env["PATH"] = str(root)
    return subprocess.run(
        [sys.executable, str(TOOLS / tool), "--root", str(root)],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(20),
    )


def measure_scan(run: Callable[[], T]) -> tuple[T, int]:
    """Measure peak Python allocations above the heap already used by the test runner.

    Parameters
    ----------
    run : Callable[[], T]
        One complete scan of a library built before the measurement.

    Returns
    -------
    tuple[T, int]
        The result and the peak increase in traced bytes during the scan.
    """
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        start, _ = tracemalloc.get_traced_memory()
        result = run()
        _, peak = tracemalloc.get_traced_memory()
        return result, peak - start
    finally:
        if not tracing:
            tracemalloc.stop()
