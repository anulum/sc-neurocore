# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the gate that refuses a test bench which cannot fail

"""A bench that finds a fault must end its simulation with an error.

Icarus Verilog returns success after ``$finish`` whatever its argument is, so a bench
that ends a failed check with a number passes on a broken circuit. The pre-commit hook
``simulation-fault-verdict`` refuses such a line. ``FINISH`` keeps the refused form out
of this file, which the hook reads too.
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
from typing import Any

import pytest
import yaml

from tests.neuron_rtl_support import needs_icarus
from tools.host_limits import time_limit

ROOT = Path(__file__).resolve().parents[1]
FINISH = "$finish"


def _hook() -> dict[str, Any]:
    """Return the configured hook."""
    configuration = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    (hook,) = [
        hook
        for repository in configuration["repos"]
        for hook in repository["hooks"]
        if hook["id"] == "simulation-fault-verdict"
    ]
    return dict(hook)


def _refused(line: str) -> bool:
    """Return whether the hook refuses ``line``: it searches its entry in every line."""
    return re.search(_hook()["entry"].encode(), line.encode()) is not None


def test_the_hook_reads_every_file_that_can_hold_a_bench() -> None:
    """Benches stand in Verilog files and in the text of Python tests and generators."""
    hook = _hook()
    assert hook["language"] == "pygrep"
    assert set(hook["types_or"]) == {"python", "verilog", "system-verilog"}


@pytest.mark.parametrize(
    ("line", "refused"),
    [
        (f"            {FINISH}(1);", True),
        (f"if (v !== 3) {FINISH} ( 2 );", True),
        (f"{FINISH}(status);", True),
        (f"{FINISH}(0);", False),
        (f"{FINISH};", False),
        (f"{FINISH}();", False),
        ('$fatal(1, "the sum is wrong");', False),
    ],
)
def test_a_number_after_a_fault_is_refused(line: str, refused: bool) -> None:
    """Only a verdict that the simulator drops is refused, not the end of a passed bench."""
    assert _refused(line) is refused


def test_no_tracked_file_holds_a_verdict_that_the_simulator_drops() -> None:
    """The whole tree passes the hook, not only the files of the next commit."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", "*.py", "*.v", "*.sv", "*.svh"],
        cwd=ROOT,
        capture_output=True,
        check=True,
        timeout=time_limit(60),
    )
    files = [ROOT / name for name in listed.stdout.decode().split("\0") if name]
    entry = re.compile(_hook()["entry"].encode())
    assert len(files) > 1000
    assert [str(file) for file in files if entry.search(file.read_bytes())] == []


@needs_icarus
@pytest.mark.parametrize(
    ("verdict", "succeeds"),
    [(f"{FINISH}(1);", True), ('$fatal(1, "the sum is wrong");', False)],
    ids=["finish", "fatal"],
)
def test_the_simulator_reports_a_fault_only_after_fatal(
    tmp_path: Path, verdict: str, succeeds: bool
) -> None:
    """The reason of the gate, on the installed simulator."""
    source, program = tmp_path / "bench.sv", tmp_path / "bench.vvp"
    source.write_text(f"module bench; initial {verdict} endmodule\n", encoding="utf-8")
    subprocess.run(
        ["iverilog", "-g2012", "-o", program, source], check=True, timeout=time_limit(60)
    )

    ended = subprocess.run(
        ["vvp", "-n", program], capture_output=True, check=False, timeout=time_limit(60)
    )

    assert (ended.returncode == 0) is succeeds
