# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the live-control benchmark and its simulations

"""Run the live-control benchmark and require that its simulations can fail."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.bench_live_control_updates import (
    PCIE_COMMIT_BENCH,
    TRAP_CAPTURE_BENCH,
    live_control_spec,
    run_pcie_commit_sim,
    run_trap_capture_sim,
    simulate,
)
from sc_neurocore.hdl_gen.bus_interface import generate_live_parameter_bank
from tests.neuron_rtl_support import needs_icarus
from tools.host_limits import time_limit

pytestmark = needs_icarus
_ROOT = Path(__file__).resolve().parents[1]


def _circuit(bus: str, module: str) -> str:
    """Return the generated bank that a bench of the benchmark drives."""
    return generate_live_parameter_bank(live_control_spec(bus), module_name=module)


def test_both_simulations_hold_on_the_generated_circuits() -> None:
    """The records of the two protocols exist, with the time of both tools."""
    for record in (
        run_trap_capture_sim(live_control_spec("axi4_lite")),
        run_pcie_commit_sim(live_control_spec("pcie")),
    ):
        assert record["passed"] is True
        assert int(str(record["compile_ns"])) > 0 and int(str(record["simulation_ns"])) > 0


@pytest.mark.parametrize(
    ("bus", "module", "bench", "correct", "wrong", "said"),
    [
        (
            "axi4_lite",
            "sc_live_params",
            TRAP_CAPTURE_BENCH,
            "& ~write_word[TRAP_WIDTH-1:0]",
            "& {TRAP_WIDTH{1'b0}}",
            "clearing the overflow takes the underflow with it",
        ),
        (
            "pcie",
            "sc_live_pcie_params",
            PCIE_COMMIT_BENCH,
            "(reg_write_checksum == observed_checksum)",
            "1'b1",
            "a wrong checksum loads a word",
        ),
    ],
    ids=["traps", "commit"],
)
def test_a_wrong_circuit_ends_the_benchmark_with_its_fault(
    bus: str, module: str, bench: str, correct: str, wrong: str, said: str
) -> None:
    """A check that does not hold is an error and not a line in the output."""
    circuit = _circuit(bus, module)
    assert circuit.count(correct) == 1

    with pytest.raises(RuntimeError, match=said):
        simulate(circuit.replace(correct, wrong), bench)


def test_a_circuit_that_does_not_compile_is_refused_with_the_words_of_the_compiler() -> None:
    """The bench of one protocol does not fit the circuit of the other."""
    with pytest.raises(RuntimeError, match="sc_live_params"):
        simulate(_circuit("pcie", "sc_live_pcie_params"), TRAP_CAPTURE_BENCH)


def test_the_command_of_the_manual_writes_the_record(tmp_path: Path) -> None:
    """The benchmark runs as documented and writes to the named file only."""
    record = tmp_path / "records" / "live_control.json"
    command = [sys.executable, "-m", "benchmarks.bench_live_control_updates", "--json", str(record)]

    done = subprocess.run(
        command, cwd=_ROOT, capture_output=True, text=True, timeout=time_limit(300)
    )

    assert (done.returncode, done.stderr) == (0, "")
    written = json.loads(record.read_text(encoding="utf-8"))
    assert written == json.loads(done.stdout)
    assert written["trap_capture"]["passed"] and written["pcie_mmio_commit_capture"]["passed"]
    assert len(written["update_results"]) == written["repeats"]
    assert written["live_update_sequence_min_ns"] <= written["live_update_sequence_median_ns"]
