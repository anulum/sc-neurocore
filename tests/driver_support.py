# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — generated drivers in Python and C
"""Load a generated Python driver and run C programs with a generated header."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from tests.bus_rtl_support import SimulatedBus
from tools.host_limits import time_limit

needs_cc = pytest.mark.skipif(shutil.which("cc") is None, reason="a C compiler builds the driver")

_BUS_BY_PIPE = """
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
static uint32_t transfer(char command, uint32_t address, uint32_t word) {
    unsigned answer;
    printf("%c %x %x\\n", command, (unsigned)address, (unsigned)word);
    fflush(stdout);
    if (scanf("%x", &answer) != 1) exit(2);
    return answer;
}
void mmio_write(uint32_t address, uint32_t word) { transfer('w', address, word); }
uint32_t mmio_read(uint32_t address) { return transfer('r', address, 0); }
#define MMIO_WR(address, word) mmio_write((address), (word))
#define MMIO_RD(address) mmio_read(address)
#define SHOW(value) printf("= %lld\\n", (long long)(value))
"""


def python_driver(source: str, bus: SimulatedBus) -> Any:
    """Return an instance of the one class in ``source`` on the simulated bus."""
    names: dict[str, Any] = {}
    exec(compile(source, "generated_driver.py", "exec"), names)
    (driver,) = (value for name, value in names.items() if name.endswith("Driver"))
    return driver(read_fn=bus.read, write_fn=bus.write)


def run_c(
    directory: Path,
    bus: SimulatedBus,
    header: str,
    statements: list[str],
    *,
    board_source: str | None = None,
) -> list[int]:
    """Build a program with ``header``, carry its transfers and return what it shows.

    Parameters
    ----------
    directory : Path
        Folder for the source and the program.
    bus : SimulatedBus
        Circuit that receives the transfers.
    header : str
        Generated driver header.
    statements : list of str
        Statements of ``main``; ``SHOW(value);`` returns an integer to the test.
    board_source : str, optional
        Link a separate board translation unit to override weak sensor functions.

    Returns
    -------
    list of int
        Shown values in order.
    """
    source, program = directory / "program.c", directory / "program"
    body = "\n".join(statements)
    source.write_text(
        f"{_BUS_BY_PIPE}\n{header}\nint main(void) {{\n{body}\nreturn 0;\n}}\n",
        encoding="utf-8",
    )
    sources = [str(source)]
    if board_source is not None:
        board = directory / "board.c"
        board.write_text(board_source, encoding="utf-8")
        sources.append(str(board))
    subprocess.run(
        ["cc", "-std=gnu11", "-Wall", "-Wextra", "-Werror", "-o", str(program), *sources],
        check=True,
        timeout=time_limit(60),
    )
    shown = []
    with subprocess.Popen(
        [str(program)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as running:
        assert running.stdin is not None
        assert running.stdout is not None
        for line in running.stdout:
            command, *numbers = line.split()
            if command == "=":
                shown.append(int(numbers[0]))
                continue
            address, word = (int(number, 16) for number in numbers)
            running.stdin.write(f"{bus.transfer(command, address, word):x}\n")
            running.stdin.flush()
    assert running.returncode == 0
    return shown
