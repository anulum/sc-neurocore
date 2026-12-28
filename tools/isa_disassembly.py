# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Native instruction streams

"""Read native instructions for the wheel and Mojo ISA checks."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Generator
from pathlib import Path

_AVX512_REGISTER = re.compile(r"%zmm[0-9]+|%k[0-7]\b")


def uses_avx512(line: str) -> bool:
    """Identify ZMM or opmask registers in one AT&T instruction line."""
    # Avoid a regular expression search on millions of unrelated instructions.
    return ("%zmm" in line or "%k" in line) and _AVX512_REGISTER.search(line) is not None


def disassembly_lines(library: Path) -> Generator[str, None, None]:
    """Read objdump through EOF and check its exit status before accepting any findings.

    A truncated archive can produce valid instructions before a later member
    fails. Callers must exhaust the iterator and discard their accumulated
    evidence if iteration raises. An OS error starting the command or reading
    its pipe propagates to the caller.

    Parameters
    ----------
    library : Path
        Native object to disassemble.

    Yields
    ------
    str
        One line of standard output, including its line ending.

    Raises
    ------
    subprocess.CalledProcessError
        The disassembler exited unsuccessfully, possibly after emitting instructions.
    """
    command = ["objdump", "-d", str(library)]
    # The scanners report the command and status themselves. A second unread
    # pipe could block objdump before it finishes writing the instructions.
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="replace"
    ) as process:
        assert process.stdout is not None
        yield from process.stdout
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
