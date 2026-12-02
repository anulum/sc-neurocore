# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Refusal paths of the stochastic sweep

"""Drive the stochastic sweep's refusal paths with real compiler output and real tools."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.engine_requirement import require_engine

#: One input word and one weight word, 0.5 and 0.75 in Q8.8.
_WORKLOAD = {"inputs": [[128]], "weights": [[192]]}
_LENGTH = 2

#: The sweep's diagnostic graph for that workload: two encoders, one AND and its count.
_DOT = """sc.graph @stochastic_dot {
  %0 = sc.input "operand_0" : rate
  %1 = sc.input "operand_1" : rate
  %2 = sc.encode %0, length=2, seed=11 : bitstream<2>
  %3 = sc.encode %1, length=2, seed=23 : bitstream<2>
  %4 = sc.and %2, %3 : bitstream
  %5 = sc.popcount %4 : u64
  sc.output "observe_2" %2
  sc.output "observe_3" %3
  sc.output "observe_4" %4
  sc.output "observe_5" %5
}
"""

_CHECKED_INPUT = """sc.graph @checked_input {
  %0 = sc.input "valid" : bool
  %1 = sc.input "enabled" : bool
  %2 = sc.input "sample" : i5
  %3 = sc.check overflow, %0, enable=%1
  sc.output "sample_out" %2
}
"""


def _dot_case() -> tuple[Any, Any, tuple[Any, ...]]:
    """Compile the diagnostic dot-product graph and the sweep's stimulus for the workload.

    Returns
    -------
    tuple
        The emitted artifact, its independent reference and the sweep stimulus.
    """
    require_engine()
    from sc_neurocore_engine import parse_ir

    from sc_neurocore.compiler.proof_transforms import RtlArtifact
    from sc_neurocore.safety_cert._stochastic_sweep_trial import DotProductWorkload, _stimulus
    from sc_neurocore.safety_cert.graph_cosim import prepare_graph_simulation

    artifact = RtlArtifact.emit(parse_ir(_DOT))
    reference, _ = prepare_graph_simulation(artifact)
    return artifact, reference, _stimulus(DotProductWorkload.from_json(_WORKLOAD), _LENGTH)


def test_capture_refuses_a_stimulus_shorter_than_reset_and_delay(tmp_path: Path) -> None:
    """A stimulus that cannot leave reset and reach an output is refused before simulation.

    Parameters
    ----------
    tmp_path : Path
        Owns the activity file that is never written.
    """
    from sc_neurocore.safety_cert.stochastic_trace import capture_stochastic_trace

    artifact, reference, rows = _dot_case()
    with pytest.raises(ValueError, match="needs at least"):
        capture_stochastic_trace(
            artifact.name,
            reference,
            artifact.verilog,
            rows[:1],
            activity_path=tmp_path / "activity.vcd",
            timeout_seconds=30,
        )


@pytest.mark.parametrize("name", ["scn_stochastic_window_tb", "scn_stochastic_window_capture"])
def test_capture_refuses_the_names_of_its_own_testbench(name: str, tmp_path: Path) -> None:
    """A design may not take the name of the bench or capture module that surround it.

    Parameters
    ----------
    name : str
        One of the two reserved testbench module names.
    tmp_path : Path
        Owns the activity file that is never written.
    """
    from sc_neurocore.safety_cert.stochastic_trace import capture_stochastic_trace

    artifact, reference, rows = _dot_case()
    with pytest.raises(ValueError, match="reserved"):
        capture_stochastic_trace(
            name,
            reference,
            artifact.verilog,
            rows,
            activity_path=tmp_path / "activity.vcd",
            timeout_seconds=30,
        )


def test_capture_refuses_a_stimulus_the_reference_terminates(tmp_path: Path) -> None:
    """A runtime check that fails in the reference leaves no complete window to observe.

    Parameters
    ----------
    tmp_path : Path
        Owns the activity file that is never written.
    """
    require_engine()
    from sc_neurocore_engine import parse_ir

    from sc_neurocore.compiler.proof_transforms import RtlArtifact
    from sc_neurocore.safety_cert.dense_cosim import CosimError
    from sc_neurocore.safety_cert.graph_cosim import prepare_graph_simulation
    from sc_neurocore.safety_cert.stochastic_trace import Cycle, capture_stochastic_trace

    artifact = RtlArtifact.emit(parse_ir(_CHECKED_INPUT))
    reference, _ = prepare_graph_simulation(artifact)
    rows = (Cycle(0, (1, 0, 0)),) * 2 + (Cycle(1, (0, 1, 3)),) * 4
    with pytest.raises(CosimError, match="runtime termination"):
        capture_stochastic_trace(
            artifact.name,
            reference,
            artifact.verilog,
            rows,
            activity_path=tmp_path / "activity.vcd",
            timeout_seconds=30,
        )


def test_capture_reports_a_design_icarus_cannot_compile(tmp_path: Path) -> None:
    """Icarus's real refusal of a malformed design surfaces as a co-simulation error.

    Parameters
    ----------
    tmp_path : Path
        Owns the activity file that is never written.
    """
    from tests.test_evidence_packet import require_simulator

    require_simulator()
    from sc_neurocore.safety_cert.dense_cosim import CosimError
    from sc_neurocore.safety_cert.stochastic_trace import capture_stochastic_trace

    artifact, reference, rows = _dot_case()
    with pytest.raises(CosimError, match="Native command"):
        capture_stochastic_trace(
            artifact.name,
            reference,
            "module broken (",
            rows,
            activity_path=tmp_path / "activity.vcd",
            timeout_seconds=30,
        )


_CAPTURE_WITHOUT_ICARUS = """
import json
import sys
from pathlib import Path

from sc_neurocore.safety_cert.dense_cosim import SimulatorUnavailableError
from sc_neurocore.safety_cert.stochastic_trace import capture_stochastic_trace
from tests.test_stochastic_sweep_guards import _dot_case

artifact, reference, rows = _dot_case()
try:
    capture_stochastic_trace(
        artifact.name,
        reference,
        artifact.verilog,
        rows,
        activity_path=Path(sys.argv[1]),
        timeout_seconds=30,
    )
except SimulatorUnavailableError as error:
    print(json.dumps(str(error)))
"""


def test_capture_without_icarus_on_the_path_is_unavailable(tmp_path: Path) -> None:
    """A real process whose PATH holds no tool reports Icarus as unavailable and writes no activity.

    Parameters
    ----------
    tmp_path : Path
        Owns the directory used as the whole PATH and the activity file that is never written.
    """
    require_engine()
    empty = tmp_path / "empty"
    empty.mkdir()
    activity = tmp_path / "activity.vcd"
    environment = {
        **os.environ,
        "PATH": str(empty),
        "PYTHONPATH": os.pathsep.join(entry for entry in sys.path if entry),
    }
    completed = subprocess.run(
        [sys.executable, "-c", _CAPTURE_WITHOUT_ICARUS, str(activity)],
        capture_output=True,
        check=False,
        env=environment,
        text=True,
        timeout=600,
    )
    assert completed.returncode == 0, completed.stderr
    assert "Icarus Verilog" in json.loads(completed.stdout.strip().splitlines()[-1])
    assert not activity.exists()


def test_agreement_refuses_a_planted_encoder_fault(tmp_path: Path) -> None:
    """A halved encoder threshold in the RTL departs from the clean reference and is refused.

    Parameters
    ----------
    tmp_path : Path
        Owns the two captured activity files.
    """
    from tests.test_evidence_packet import require_simulator

    require_simulator()
    from sc_neurocore.hdl.resources import baseline_primitive_text
    from sc_neurocore.safety_cert.dense_cosim import CosimError
    from sc_neurocore.safety_cert.stochastic_trace import (
        Cycle,
        capture_stochastic_trace,
        require_agreement,
    )

    artifact, reference, _ = _dot_case()
    # Long enough for the halved threshold to change some encoder bit.
    rows = (Cycle(0, (128, 192)),) * 2 + (Cycle(1, (128, 192)),) * 256
    original = baseline_primitive_text("sc_bitstream_encoder.v")
    fault = original.replace("module sc_bitstream_encoder", "module biased_encoder", 1).replace(
        "rnd_value < x_value", "rnd_value < (x_value >> 1)", 1
    )
    mutated = artifact.verilog.replace("sc_bitstream_encoder", "biased_encoder", 1)
    assert mutated != artifact.verilog and "x_value >> 1" in fault
    clean = capture_stochastic_trace(
        artifact.name,
        reference,
        artifact.verilog,
        rows,
        activity_path=tmp_path / "clean.vcd",
        timeout_seconds=30,
    )
    require_agreement(clean, "clean RTL")
    planted = capture_stochastic_trace(
        artifact.name,
        reference,
        mutated + fault,
        rows,
        activity_path=tmp_path / "planted.vcd",
        timeout_seconds=30,
    )
    with pytest.raises(CosimError, match="planted RTL disagrees with its reference at cycle"):
        require_agreement(planted, "planted RTL")


def test_measured_windows_refuse_a_count_that_disagrees_with_its_bits() -> None:
    """A committed popcount that is not the sum of its window's AND bits is refused."""
    require_engine()
    from sc_neurocore.compiler._ir_equivalence_reference import RESET_CYCLES
    from sc_neurocore.safety_cert._stochastic_sweep_trial import (
        DotProductWorkload,
        _measure_windows,
    )
    from sc_neurocore.safety_cert.dense_cosim import CosimError

    workload = DotProductWorkload.from_json(_WORKLOAD)
    # Columns: input encoder, weight encoder, AND term, committed count.
    rows = [(0, 0, 0, 0)] * (RESET_CYCLES + 2 * _LENGTH)
    rows[RESET_CYCLES + 2 * _LENGTH - 1] = (0, 0, 0, 1)
    with pytest.raises(CosimError, match="popcount disagrees"):
        _measure_windows(tuple(rows), workload, _LENGTH)


def test_only_probabilistic_guarantees_receive_the_sampled_budget() -> None:
    """The sampled error budget attaches to PROBABILISTIC entries of AND gates and nothing else."""
    require_engine()
    from sc_neurocore.safety_cert.stochastic_sweep import SweepConfig, _attach_seed_evidence

    guarantees: dict[str, Any] = {
        "operations": [
            {"operation": "sc.encode", "guarantees": [{"class": "PROBABILISTIC"}]},
            {
                "operation": "sc.and",
                "guarantees": [{"class": "EXACT"}, {"class": "PROBABILISTIC"}],
            },
        ]
    }
    budget: dict[str, Any] = {"term": 0}
    expectation: dict[str, object] = {"mean_signed_error": {"numerator": 1, "denominator": 8}}
    _attach_seed_evidence(guarantees, [budget], [expectation], SweepConfig(lengths=(1,)))
    encode, conjunction = guarantees["operations"]
    exact, probabilistic = conjunction["guarantees"]
    assert encode["guarantees"] == [{"class": "PROBABILISTIC"}]
    assert exact == {"class": "EXACT"}
    assert probabilistic["empirical_error"]["seed_trials"] == 16
    assert probabilistic["empirical_error"]["term"] == 0
    assert probabilistic["analytical_seed_expectation"]["mean_signed_error"]["denominator"] == 8
    assert budget["analytical_seed_expectation"] is expectation


def test_sweep_cli_reports_a_simulator_timeout_as_disagreement(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A tool limit no simulation can meet stops the real sweep with exit 1 and no report.

    Parameters
    ----------
    tmp_path : Path
        Owns the workload and the prospective report.
    capsys : pytest.CaptureFixture[str]
        Captures the CLI diagnostic.
    """
    require_engine()
    from tests.test_evidence_packet import require_simulator

    require_simulator()
    from sc_neurocore.cli import main

    workload, report = tmp_path / "dot.json", tmp_path / "sweep.json"
    workload.write_text(json.dumps(_WORKLOAD), encoding="utf-8")
    status = main(
        [
            "evidence-packet",
            "sweep",
            str(workload),
            "-o",
            str(report),
            "--lengths",
            "1",
            "--trials",
            "2",
            "--timeout-seconds",
            "0.000001",
        ]
    )
    assert status == 1
    assert "Error: Native command failed" in capsys.readouterr().out
    assert not report.exists()


def test_fixed_point_scores_must_equal_the_exact_dot_products() -> None:
    """A sampled baseline score other than the exact integer dot product is refused."""
    require_engine()
    from sc_neurocore.safety_cert._fixed_point_sweep_baseline import _require_exact_scores
    from sc_neurocore.safety_cert._stochastic_sweep_trial import DotProductWorkload
    from sc_neurocore.safety_cert.dense_cosim import CosimError

    workload = DotProductWorkload.from_json(_WORKLOAD)
    _require_exact_scores(((128 * 192,),), workload)
    with pytest.raises(CosimError, match="exact raw dot products"):
        _require_exact_scores(((128 * 192 - 1,),), workload)


def test_a_baseline_route_that_does_not_pass_sets_the_sweep_exit_status(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unmeetable clock or a missing router stops the sweep on the baseline's own verdict.

    Parameters
    ----------
    tmp_path : Path
        Owns the workload and the report.
    capsys : pytest.CaptureFixture[str]
        Captures the CLI's baseline diagnostic.
    """
    require_engine()
    from tests.test_evidence_packet import require_simulator

    require_simulator()
    from sc_neurocore.cli import main

    workload, report = tmp_path / "dot.json", tmp_path / "sweep.json"
    workload.write_text(json.dumps(_WORKLOAD), encoding="utf-8")
    status = main(
        [
            "evidence-packet",
            "sweep",
            str(workload),
            "-o",
            str(report),
            "--lengths",
            "1",
            "--trials",
            "2",
            "--max-encoder-bias",
            "1",
            "--clock-mhz",
            "5000",
            "--binary-baseline",
        ]
    )
    verdict = json.loads(report.read_bytes())["binary_baseline"]["verdict"]
    assert verdict in {"violation", "undetermined"}
    assert status == (1 if verdict == "violation" else 2)
    assert f"Fixed-point baseline route: {verdict}" in capsys.readouterr().out


def test_compact_scores_must_equal_the_diagnostic_projection() -> None:
    """Every edge's compact score must be the row sum of the diagnostic product counts."""
    require_engine()
    from sc_neurocore.safety_cert._stochastic_score_interface import verify_projection
    from sc_neurocore.safety_cert.dense_cosim import CosimError

    diagnostic = [(1, 0, 1, 2, 3), (0, 1, 0, 4, 1)]
    verify_projection(diagnostic, [(5,), (5,)], 2, 2)
    with pytest.raises(CosimError, match="at cycle 1"):
        verify_projection(diagnostic, [(5,), (6,)], 2, 2)


def test_harness_reports_a_design_icarus_cannot_compile() -> None:
    """Icarus's real refusal of a malformed wrapper is a harness co-simulation failure."""
    from tests.test_evidence_packet import require_simulator

    require_simulator()
    from sc_neurocore.safety_cert._dot_measurement_harness import _verify
    from sc_neurocore.safety_cert.dense_cosim import CosimError

    bench = "module measurement_tb; initial $finish; endmodule\n"
    with pytest.raises(CosimError, match="co-simulation failed"):
        _verify("module broken (", bench, 1, 30)


def test_harness_requires_every_transaction_to_complete() -> None:
    """A bench that ends without reporting its transactions does not qualify the harness."""
    from tests.test_evidence_packet import require_simulator

    require_simulator()
    from sc_neurocore.safety_cert._dot_measurement_harness import _verify
    from sc_neurocore.safety_cert.dense_cosim import CosimError

    bench = "module measurement_tb; initial $finish; endmodule\n"
    with pytest.raises(CosimError, match="did not complete every transaction"):
        _verify("module idle; endmodule\n", bench, 1, 30)


_WITHOUT_ICARUS = """
import json
from sc_neurocore.safety_cert._dot_measurement_harness import _verify
from sc_neurocore.safety_cert.dense_cosim import SimulatorUnavailableError

try:
    _verify("module idle; endmodule", "module measurement_tb; endmodule", 1, 30)
except SimulatorUnavailableError as error:
    print(json.dumps(str(error)))
"""


def test_without_icarus_on_the_path_the_harness_is_unavailable(tmp_path: Path) -> None:
    """A real process whose PATH holds no tool reports Icarus as unavailable, not as a failure.

    Parameters
    ----------
    tmp_path : Path
        Owns the empty directory used as the whole PATH.
    """
    require_engine()
    empty = tmp_path / "empty"
    empty.mkdir()
    environment = {
        **os.environ,
        "PATH": str(empty),
        "PYTHONPATH": os.pathsep.join(entry for entry in sys.path if entry),
    }
    completed = subprocess.run(
        [sys.executable, "-c", _WITHOUT_ICARUS],
        capture_output=True,
        check=False,
        env=environment,
        text=True,
        timeout=600,
    )
    assert completed.returncode == 0, completed.stderr
    assert "Icarus Verilog" in json.loads(completed.stdout.strip().splitlines()[-1])


def test_the_encoder_orbit_must_be_one_full_nonzero_period() -> None:
    """Only a single closed orbit through every nonzero state supports exact expectations."""
    require_engine()
    from sc_neurocore.safety_cert._stochastic_seed_model import (
        ENCODER_PERIOD,
        _encoder_cycle,
        _require_full_period,
    )

    assert len(_encoder_cycle()) == ENCODER_PERIOD
    with pytest.raises(ValueError, match="full nonzero period"):
        _require_full_period([1, 2, 3], 1)
