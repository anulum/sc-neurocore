# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Formal fixed-point transition replay

"""Run sampled transition proofs on freshly emitted fixed-point catalogue modules."""

from pathlib import Path

import pytest

from sc_neurocore.compiler._sby_runner import formal_tools_available, run_sby_task
from sc_neurocore.neurons.universal_dsl import UniversalNeuron
from tools.host_limits import time_limit


def requires_formal_tools(solver: str) -> pytest.MarkDecorator:
    """Mark only jobs whose selected solver or formal tools are unavailable."""
    return pytest.mark.skipif(
        not formal_tools_available(solver),
        reason=f"Requires Yosys, SBY and {solver}",
    )


_JOB = """[options]
mode {mode}
depth {depth}

[engines]
smtbmc {solver}

[script]
read -formal dut.v check.v
prep -top check_transition -flatten
# Lower the initialised exponential ROM to logic for the induction step.
memory_map
opt -full
wreduce
opt -full

[files]
dut.v
check.v
"""


def check_transition(
    tmp_path: Path,
    mode: str,
    *,
    schema: str,
    module: str,
    harness: str,
    witnesses: int,
    solver: str,
    width: int = 16,
    fraction: int = 8,
    cover_depth: int = 6,
) -> None:
    """Require successful induction or a solver witness for every named cover condition."""
    source = UniversalNeuron.from_schema(schema).to_verilog(
        module_name=module, data_width=width, fraction=fraction, function_lowering="lut-v1"
    )
    (tmp_path / "dut.v").write_text(source, encoding="utf-8")
    (tmp_path / "check.v").write_text(harness, encoding="utf-8")
    (tmp_path / "job.sby").write_text(
        _JOB.format(solver=solver, mode=mode, depth=cover_depth if mode == "cover" else 5),
        encoding="utf-8",
    )
    run = run_sby_task(tmp_path, "job.sby", timeout_s=time_limit(120))
    assert (run.returncode, run.verdict, run.rc) == (0, "PASS", 0), run.stdout[-2500:]
    assert (tmp_path / "job/status").read_text().split()[0] == "PASS"
    if mode == "cover":
        assert run.stdout.count("Reached cover statement") == witnesses
    else:
        assert "Temporal induction successful" in run.stdout
