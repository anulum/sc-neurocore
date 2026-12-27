# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Follow the formal verification guide with the real tools

"""Run the formal verification guide from top to bottom and compare what it states."""

from __future__ import annotations

import contextlib
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from tools.host_limits import time_limit

GUIDE = Path(__file__).resolve().parents[1] / "docs" / "guides" / "formal_verification.md"

needs_solver = pytest.mark.skipif(
    not (shutil.which("sby") and shutil.which("yices-smt2")),
    reason="SymbiYosys or Yices is not installed",
)


@needs_solver
def test_the_guide_reaches_the_answers_that_it_states(tmp_path: Path) -> None:
    """The proof passes, the unbounded input fails with its trace, and the spike is reached."""
    text = GUIDE.read_text(encoding="utf-8")
    session: dict[str, Any] = {}
    answers: list[str] = []
    with contextlib.chdir(tmp_path):
        for language, block in re.findall(r"^```(\w+)\n(.*?)^```$", text, re.M | re.S):
            if language == "python":
                exec(compile(block, GUIDE.name, "exec"), session)
            elif language == "bash":
                run = subprocess.run(
                    shlex.split(block),
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=time_limit(120),
                )
                (answer,) = re.findall(r"DONE \(.*\)", run.stdout)
                assert answer in text
                answers.append(answer)
                if "FAIL" in answer:
                    assert (tmp_path / "sc_lif/engine_0/trace.vcd").is_file()
                    assert (tmp_path / "sc_lif/engine_0/trace_tb.v").is_file()
                    failed = run.stdout
            else:
                assert block.strip() in failed
    assert answers == ["DONE (PASS, rc=0)", "DONE (FAIL, rc=2)", "DONE (PASS, rc=0)"]
