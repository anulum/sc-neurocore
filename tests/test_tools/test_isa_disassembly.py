# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Native instruction stream tests

"""Check complete, failed and interrupted reads of GNU binutils output."""

from __future__ import annotations

import subprocess
from contextlib import closing
from pathlib import Path

import pytest

from tests.isa_objects import build_library, disassemble, incomplete_library
from tools.isa_disassembly import disassembly_lines, uses_avx512


def test_native_output_order_and_markers(tmp_path: Path) -> None:
    """Keep every line from the actual native command in order, including empty ones."""
    library = build_library(tmp_path / "lib add.so", wide=3, cpuid=True)
    reference = disassemble(library)
    reference.check_returncode()
    lines = list(disassembly_lines(library))
    assert "".join(lines) == reference.stdout
    assert sum(uses_avx512(line) for line in lines) == 6
    assert not uses_avx512("kmovw %k10,%eax")
    assert not uses_avx512("call <prefix%zmm>")


def test_failure_after_valid_output(tmp_path: Path) -> None:
    """An archive with an unreadable second member fails after the first was read."""
    library = incomplete_library(tmp_path)
    reference = disassemble(library)
    assert reference.returncode != 0
    lines: list[str] = []
    with pytest.raises(subprocess.CalledProcessError) as error:
        lines.extend(disassembly_lines(library))
    assert error.value.returncode == reference.returncode
    assert error.value.cmd == reference.args
    assert "".join(lines) == reference.stdout
    assert sum(uses_avx512(line) for line in lines) == 20


def test_closing_an_unfinished_stream(tmp_path: Path) -> None:
    """Release the pipe of a producer with substantially more output than a pipe holds."""
    library = build_library(tmp_path / "liblarge.so", vectors=32768)
    with closing(disassembly_lines(library)) as lines:
        assert any("%ymm0" in line for line in lines)
    assert list(lines) == []
