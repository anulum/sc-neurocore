# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Numeric co-simulation trace integrity

"""Prevent partial execution and unknown hardware values from passing co-simulation."""

from __future__ import annotations

import subprocess
import sys

import pytest

from tests import bit_true_cosim_support as cosim


@pytest.mark.parametrize(
    "bad",
    ["0 x", "1 Z", "x", "0 --1", "0 ²", "0 １", "0 1.0", "0", "0 2 3", "unexpected warning"],
)
def test_invalid_observation_between_valid_samples_is_fatal(bad: str) -> None:
    """An extra corrupt observation cannot disappear from an otherwise equal trace."""
    with pytest.raises(ValueError, match="line 2"):
        cosim._rows(f"0 0\n{bad}\n1 -1\n")


@pytest.mark.parametrize("text", ["", "   \n", "top.v:20: $finish called at 0 (1s)\n"])
def test_empty_trace_cannot_establish_equivalence(text: str) -> None:
    """Two missing traces never establish bit equality."""
    with pytest.raises(ValueError, match="empty"):
        cosim._rows(text)


@pytest.mark.parametrize(
    "end",
    [
        "dir with spaces/tb.v:34: $finish called at 36000 (1ps)\n",
        "- /tmp/tb.sv:23: Verilog $finish\n",
    ],
)
def test_simulator_completion_is_only_valid_after_samples(end: str) -> None:
    """Accept a final Icarus or Verilator diagnostic while retaining signed state words."""
    rows = "0 -9223372036854775808\n1 9223372036854775807\n"
    assert cosim._rows(rows + end) == [line.split() for line in rows.splitlines()]
    with pytest.raises(ValueError, match="line 3"):
        cosim._rows(rows + end + rows)


def test_failed_process_cannot_supply_a_complete_trace() -> None:
    """Preserve a child failure even if all expected numeric observations precede it."""
    command = [sys.executable, "-c", "print('0 -3'); raise SystemExit(7)"]
    with pytest.raises(subprocess.CalledProcessError) as failure:
        cosim._run_trace(command, 1, 1)
    assert failure.value.returncode == 7
    assert failure.value.stdout == "0 -3\n"


@pytest.mark.parametrize(("steps", "states"), [(1, 2), (3, 2), (2, 1), (2, 3)])
def test_complete_program_requires_every_sample_and_state(steps: int, states: int) -> None:
    """Reject missing or extra steps and consistently truncated or expanded rows."""
    command = [sys.executable, "-c", "print('0 3 -5'); print('1 7 9')"]
    with pytest.raises(ValueError, match="expected"):
        cosim._run_trace(command, steps, states)
