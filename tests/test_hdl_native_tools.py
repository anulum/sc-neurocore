# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Native command runner tests

"""Run real programs that end well, end badly, never end or cannot start."""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_neurocore.hdl.native_tools import (
    NativeExecutionError,
    native_tool_version,
    run_native_command,
)
from tools.host_limits import time_limit

UNREPORTED = "available-version-unreported"


def _program(folder: Path, text: str) -> str:
    """Write an executable file of the given text and return its path."""
    program = folder / "tool"
    program.write_text(text, encoding="utf-8")
    program.chmod(0o755)
    return str(program)


def test_a_finished_command_returns_both_streams(tmp_path: Path) -> None:
    """Arguments reach the program as they are, without a shell that would expand them."""
    program = _program(tmp_path, '#!/bin/sh\necho "$1"\necho warning >&2\n')
    done = run_native_command([program, "$HOME *"], timeout_seconds=time_limit(60.0))
    assert (done.returncode, done.stdout, done.stderr) == (0, "$HOME *\n", "warning\n")


def test_output_that_is_no_utf8_is_still_an_answer(tmp_path: Path) -> None:
    """A tool that prints a name in another encoding has not failed."""
    program = _program(tmp_path, "#!/bin/sh\nprintf 'M\\374ller 1.0\\n'\n")
    done = run_native_command([program], timeout_seconds=time_limit(60.0))
    assert done.stdout == "M\N{REPLACEMENT CHARACTER}ller 1.0\n"
    assert native_tool_version(program, "gcc") == done.stdout.rstrip()


def test_another_status_fails_unless_the_caller_reads_it(tmp_path: Path) -> None:
    """The message holds the status and the error text on one line, or the output."""
    program = _program(
        tmp_path, "#!/bin/sh\necho output\nprintf 'compile\\nfailed\\n' >&2\nexit 2\n"
    )
    limit = time_limit(60.0)
    with pytest.raises(
        NativeExecutionError, match=r"^Native command 'tool' exited 2: compile failed$"
    ):
        run_native_command([program], timeout_seconds=limit)
    assert (
        run_native_command([program], timeout_seconds=limit, accepted_codes=(0, 2)).returncode == 2
    )
    silent = _program(tmp_path, "#!/bin/sh\necho output\nexit 3\n")
    with pytest.raises(NativeExecutionError, match=r"exited 3: output$"):
        run_native_command([silent], timeout_seconds=limit)


@pytest.mark.parametrize("state", ["absent", "no program", "not executable", "endless"])
def test_a_command_without_an_end_is_one_failure(tmp_path: Path, state: str) -> None:
    """A tool that is missing, damaged, not allowed or too slow is named without its path."""
    program = _program(tmp_path, "#!/bin/sh\nexec sleep 86400\n")
    if state == "absent":
        Path(program).unlink()
    elif state == "no program":
        Path(program).write_text("not a program\n", encoding="utf-8")
    elif state == "not executable":
        Path(program).chmod(0o644)
    limit = time_limit(60.0)
    if state == "endless":
        limit = 0.0  # expires: a program that never ends is stopped at once
    with pytest.raises(NativeExecutionError) as failure:
        run_native_command([program], timeout_seconds=limit)
    assert str(failure.value) == "Native command failed: tool."
    if state != "endless":
        assert native_tool_version(program, "gcc") == UNREPORTED


@pytest.mark.parametrize(
    ("name", "option"), [("iverilog", "-V"), ("vvp", "-V"), ("gcc", "--version")]
)
def test_a_version_is_the_first_line_a_tool_prints(tmp_path: Path, name: str, option: str) -> None:
    """Icarus is asked in its own way; a tool may answer on either stream or not at all."""
    asked = _program(tmp_path, '#!/bin/sh\necho "asked $1"\necho second line\n')
    assert native_tool_version(asked, name) == f"asked {option}"
    warned = _program(tmp_path, "#!/bin/sh\necho 'tool 7.1' >&2\n")
    assert native_tool_version(warned, name) == "tool 7.1"
    silent = _program(tmp_path, "#!/bin/sh\nexit 0\n")
    assert native_tool_version(silent, name) == UNREPORTED
