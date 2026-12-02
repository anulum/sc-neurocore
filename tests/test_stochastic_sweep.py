# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Real stochastic sweep CLI tests

"""Exercise native model compilation, simulation, and routed sweep decisions."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from sc_neurocore.cli import main
from tests.engine_requirement import require_engine

require_engine()

from sc_neurocore.safety_cert.stochastic_sweep import (
    DotProductWorkload,
    SweepConfig,
)
from tests.test_evidence_packet import require_simulator


def test_compiled_dot_sweep_exports_an_empirical_budget_and_pareto_report(tmp_path: Path) -> None:
    """Run both seed policies with validated samples, histories and estimate provenance."""
    require_simulator()
    workload, report = tmp_path / "dot.json", tmp_path / "sweep.json"
    workload.write_text(
        '{"inputs":[[128,192],[32,224],[176,96]],"weights":[[192,64],[64,160]]}',
        encoding="utf-8",
    )
    args = [
        "evidence-packet",
        "sweep",
        str(workload),
        "-o",
        str(report),
        "--lengths",
        "16",
        "64",
        "--trials",
        "3",
        "--max-encoder-bias",
        "1",
    ]
    installed = bool(shutil.which("yosys") and shutil.which("nextpnr-ecp5"))
    assert main(args) == (0 if installed else 2)
    data = json.loads(report.read_bytes())
    assert data["power"]["kind"] == "estimate"
    assert {(point["length"], point["seed_policy"]) for point in data["points"]} == {
        (16, "shared"),
        (16, "separate"),
        (64, "shared"),
        (64, "separate"),
    }
    assert bool(data["pareto_indices"]) is installed
    for point in data["points"]:
        assert len(point["operation_error_budgets"]) == 4
        assert len(point["seed_trials"]) == 3
        assert point["encoder_bias_pass"]
        error = point["absolute_dot_error"]
        assert error["lower"] <= error["mean"] <= error["upper"]
        assert point["modeled_dynamic_mw"] > 0
        assert point["representative_route"]["verdict"] == ("pass" if installed else "undetermined")
        guarantees = point["representative_guarantees"]
        empirical = [
            evidence
            for entry in guarantees["operations"]
            for evidence in entry["guarantees"]
            if "empirical_error" in evidence
        ]
        assert len(empirical) == 4
        assert all(
            evidence["class"] == "PROBABILISTIC" and evidence["bound"] is None
            for evidence in empirical
        )
        for trial in point["seed_trials"]:
            assert len(trial["ir_sha256"]) == len(trial["rtl_sha256"]) == 64
            assert len(trial["dot_errors"]) == 3 and len(trial["dot_errors"][0]) == 2
            if point["seed_policy"] == "shared":
                assert trial["seeds"][:2] == trial["seeds"][2:4] == trial["seeds"][4:]


def test_sweep_cli_refuses_to_admit_an_encoder_over_the_bias_limit(tmp_path: Path) -> None:
    """A real short window with unrepresentative encoder marginals has no feasible point."""
    require_simulator()
    workload, output = tmp_path / "input.json", tmp_path / "out.json"
    workload.write_text('{"inputs":[[128]],"weights":[[128]]}', encoding="utf-8")
    assert (
        main(
            [
                "evidence-packet",
                "sweep",
                str(workload),
                "-o",
                str(output),
                "--lengths",
                "1",
                "--trials",
                "3",
                "--max-encoder-bias",
                "0",
            ]
        )
        == 1
    )
    report = json.loads(output.read_bytes())
    assert report["pareto_indices"] == []
    assert all(
        point["max_observed_encoder_bias"] > 0 and point["verdict"] == "violation"
        for point in report["points"]
    )


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"inputs": [False], "weights": [[64]]},
        {"inputs": [], "weights": [[64]]},
        {"inputs": [[64, 64]], "weights": [[64]]},
        {"inputs": [[True]], "weights": [[64]]},
        {"inputs": [[257]], "weights": [[64]]},
    ],
)
def test_stochastic_workload_checks_model_words_and_geometry(raw: object) -> None:
    """A malformed workload cannot generate probabilities or slip into native IR."""
    with pytest.raises(ValueError, match="workload|vectors|width"):
        DotProductWorkload.from_json(raw)


@pytest.mark.parametrize(
    "make",
    [
        lambda: SweepConfig(lengths=(0,)),
        lambda: SweepConfig(lengths=(1, 1)),
        lambda: SweepConfig(lengths=()),
        lambda: SweepConfig(lengths=(16,), trials=1),
        lambda: SweepConfig(lengths=(16,), confidence=1.0),
        lambda: SweepConfig(lengths=(16,), max_encoder_bias=-0.1),
        lambda: SweepConfig(lengths=(16,), target="unsupported"),
        lambda: SweepConfig(lengths=(16,), clock_mhz=0),
        lambda: SweepConfig(lengths=(16,), voltage=-1),
        lambda: SweepConfig(lengths=(16,), timeout_seconds=0),
    ],
)
def test_stochastic_sweep_config_refuses_invalid_experiments(
    make: Callable[[], SweepConfig],
) -> None:
    """Configuration rejects invalid work before any compilation or routing."""
    with pytest.raises(ValueError):
        make()


def test_sweep_cli_invalid_workload_writes_no_report(tmp_path: Path) -> None:
    """Invalid inputs exit before creating a sweep output."""
    source, output = tmp_path / "bad.json", tmp_path / "sweep.json"
    source.write_text("{}", encoding="utf-8")
    assert (
        main(["evidence-packet", "sweep", str(source), "-o", str(output), "--lengths", "16"]) == 2
    )
    assert not output.exists()
