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
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import pytest

from sc_neurocore.cli import main
from tests.engine_requirement import require_engine

require_engine()

from sc_neurocore.safety_cert.stochastic_sweep import (
    DotProductWorkload,
    SweepConfig,
    sweep_stochastic_dot_product,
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
    assert "binary_baseline" not in data
    assert "binary_baseline" not in data["config"]
    assert "measurement_harness" not in data and "measurement_harness" not in data["config"]
    assert "classification" not in data
    assert "labels" not in data["workload"]
    assert "minimum_accuracy" not in data["config"]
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
        interface = point["representative_route"]["score_interface"]
        assert interface["port_bits"] < interface["diagnostic_port_bits"]
        assert interface["ir_sha256"] == point["seed_trials"][0]["score_ir_sha256"]
        assert interface["rtl_sha256"] == point["seed_trials"][0]["score_rtl_sha256"]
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
        conjunctions = [
            entry for entry in guarantees["operations"] if entry["operation"] == "sc.and"
        ]
        assert [len(entry["guarantees"]) for entry in conjunctions] == [1, 1, 1, 1]
        assert [evidence["empirical_error"]["term"] for evidence in empirical] == [0, 1, 2, 3]
        assert {evidence["empirical_error"]["seed_trials"] for evidence in empirical} == {3}
        assert not any(
            "empirical_error" in evidence
            for entry in guarantees["operations"]
            if entry["operation"] != "sc.and"
            for evidence in entry["guarantees"]
        )
        for trial in point["seed_trials"]:
            assert len(trial["ir_sha256"]) == len(trial["rtl_sha256"]) == 64
            assert "classification" not in trial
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
    ("seed", "expected_biases", "expected_status"),
    [(9, (0.0, 0.0), 0), (16, (-0.25, 0.25), 1)],
    ids=["balanced-draws", "planted-bias"],
)
def test_opposite_biases_in_two_workload_rows_cannot_hide_an_encoder_violation(
    tmp_path: Path,
    seed: int,
    expected_biases: tuple[float, float],
    expected_status: int,
) -> None:
    """Gate per-row bias even when the real RTL has zero mean signed product error.

    The one-bit windows expose the selected first LFSR states. Seed 9 draws once
    below a quarter and once above three quarters; seed 16 places all four draws
    between the two thresholds. Multiplying by one isolates the input bias.
    """
    require_simulator()
    source, output = tmp_path / "case-bias.json", tmp_path / "sweep.json"
    source.write_text('{"inputs":[[64],[192]],"weights":[[256]]}', encoding="utf-8")
    status = main(
        [
            "evidence-packet",
            "sweep",
            str(source),
            "-o",
            str(output),
            "--lengths",
            "1",
            "--trials",
            "4",
            "--seed",
            str(seed),
            "--seed-policies",
            "separate",
            "--max-encoder-bias",
            "0.125",
        ]
    )
    report = json.loads(output.read_bytes())
    (point,) = report["points"]
    (budget,) = point["operation_error_budgets"]
    assert budget["signed_error"]["mean"] == 0
    assert (
        tuple(case["left_bias"]["mean"] for case in budget["case_encoder_bias"]) == expected_biases
    )
    assert all(case["right_bias"]["mean"] == 0 for case in budget["case_encoder_bias"])
    assert point["max_observed_encoder_bias"] == max(map(abs, expected_biases))
    assert point["encoder_bias_pass"] is (expected_status == 0)
    installed = bool(shutil.which("yosys") and shutil.which("nextpnr-ecp5"))
    assert point["representative_route"]["verdict"] == ("pass" if installed else "undetermined")
    assert status == (expected_status if installed or expected_status else 2)
    assert report["pareto_indices"] == ([0] if installed and expected_status == 0 else [])


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"inputs": [False], "weights": [[64]]},
        {"inputs": [], "weights": [[64]]},
        {"inputs": [[64, 64]], "weights": [[64]]},
        {"inputs": [[True]], "weights": [[64]]},
        {"inputs": [[257]], "weights": [[64]]},
        {"inputs": [[256]], "weights": [[64]], "labels": [0]},
        {"inputs": [[256]], "weights": [[64], [128]], "labels": None},
        {"inputs": [[256]], "weights": [[64], [128]], "labels": []},
        {"inputs": [[256]], "weights": [[64], [128]], "labels": [True]},
        {"inputs": [[256]], "weights": [[64], [128]], "labels": [-1]},
        {"inputs": [[256]], "weights": [[64], [128]], "labels": [2]},
    ],
)
def test_stochastic_workload_checks_model_words_and_geometry(raw: object) -> None:
    """A malformed workload cannot generate probabilities or slip into native IR."""
    with pytest.raises(ValueError, match="workload|vectors|width|labels"):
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
        lambda: SweepConfig(lengths=(16,), timeout_seconds=0),  # expires: zero is refused
        lambda: SweepConfig(lengths=(16,), minimum_accuracy=-0.1),
        lambda: SweepConfig(lengths=(16,), minimum_accuracy=1.1),
        lambda: SweepConfig(lengths=(16,), minimum_accuracy=float("nan")),
        lambda: SweepConfig(lengths=(16,), minimum_accuracy=True),
        lambda: SweepConfig(lengths=(16,), seed_policies=()),
        lambda: SweepConfig(lengths=(16,), seed_policies=("shared", "shared")),
        lambda: SweepConfig(lengths=(16,), seed_policies=("unrecognized",)),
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


@pytest.mark.parametrize(
    ("labels", "confidence", "expected_gate", "expected_exit"),
    [
        ([0, 1, 0], ".5", "pass", 0),
        ([1, 0, 1], ".5", "violation", 1),
        ([0, 1, 0], ".95", "undetermined", 2),
    ],
)
def test_labelled_sweep_uses_committed_rtl_counts_and_accuracy_bounds(
    tmp_path: Path,
    labels: list[int],
    confidence: str,
    expected_gate: str,
    expected_exit: int,
) -> None:
    """Classify real RTL counts with deterministic ties and a tri-state accuracy gate."""
    require_simulator()
    source = tmp_path / "labelled.json"
    output = tmp_path / "sweep.json"
    source.write_text(
        json.dumps(
            {
                "inputs": [[256, 0], [0, 256], [0, 0]],
                "weights": [[256, 0], [0, 256]],
                "labels": labels,
            }
        ),
        encoding="utf-8",
    )
    installed = bool(shutil.which("yosys") and shutil.which("nextpnr-ecp5"))
    assert main(
        [
            "evidence-packet",
            "sweep",
            str(source),
            "-o",
            str(output),
            "--lengths",
            "16",
            "--trials",
            "3",
            "--max-encoder-bias",
            "1",
            "--confidence",
            confidence,
            "--minimum-accuracy",
            ".5",
        ]
    ) == (expected_exit if installed or expected_exit else 2)
    data = json.loads(output.read_bytes())
    baseline = data["classification"]["baseline"]
    assert baseline["predictions"] == [0, 1, 0] and baseline["tied_cases"] == [2]
    assert baseline["scores"] == [[65536, 0], [0, 65536], [0, 0]]
    verdict = "undetermined" if not installed and expected_gate == "pass" else expected_gate
    assert bool(data["pareto_indices"]) == (verdict == "pass")
    for point in data["points"]:
        result = point["classification"]
        assert point["verdict"] == verdict
        assert result["requirement"] == {"minimum": 0.5, "verdict": expected_gate}
        assert result["accuracy"]["mean"] == float(labels == [0, 1, 0])
        for trial in point["seed_trials"]:
            classification = trial["classification"]
            assert classification["predictions"] == [0, 1, 0]
            assert classification["tied_cases"] == [2]
            assert classification["accuracy"] == result["accuracy"]["mean"]
            for scores, terms in zip(classification["scores"], trial["term_errors"], strict=True):
                assert scores == [
                    sum(round(term["observed"] * point["length"]) for term in terms[i : i + 2])
                    for i in (0, 2)
                ]


def test_sweep_rejects_an_accuracy_requirement_without_labels(tmp_path: Path) -> None:
    """An accuracy floor without ground truth is refused before simulation."""
    source, output = tmp_path / "unknown.json", tmp_path / "sweep.json"
    source.write_text('{"inputs":[[128]],"weights":[[192]]}', encoding="utf-8")
    assert (
        main(
            [
                "evidence-packet",
                "sweep",
                str(source),
                "-o",
                str(output),
                "--lengths",
                "16",
                "--minimum-accuracy",
                ".5",
            ]
        )
        == 2
    )
    assert not output.exists()


def test_sweep_retains_a_more_accurate_classifier_despite_larger_dot_error(
    tmp_path: Path,
) -> None:
    """Keep both designs when class accuracy and score error favour different RTL."""
    require_simulator()
    source, output = tmp_path / "workload.json", tmp_path / "sweep.json"
    source.write_text(
        '{"inputs":[[128,192],[32,224],[176,96]],"weights":[[192,64],[64,160]],"labels":[1,1,0]}',
        encoding="utf-8",
    )
    installed = bool(shutil.which("yosys") and shutil.which("nextpnr-ecp5"))
    assert main(
        [
            "evidence-packet",
            "sweep",
            str(source),
            "-o",
            str(output),
            "--lengths",
            "64",
            "--trials",
            "12",
            "--confidence",
            ".9",
            "--max-encoder-bias",
            "1",
        ]
    ) == (0 if installed else 2)
    report = json.loads(output.read_bytes())
    separate, shared = report["points"]
    assert separate["seed_policy"] == "separate" and shared["seed_policy"] == "shared"
    assert separate["absolute_dot_error"]["upper"] < shared["absolute_dot_error"]["upper"]
    assert separate["post_reset_latency_cycles"] == shared["post_reset_latency_cycles"]
    assert separate["modeled_window_energy_nj"] <= shared["modeled_window_energy_nj"]
    assert (
        separate["classification"]["accuracy"]["lower"]
        < shared["classification"]["accuracy"]["lower"]
    )
    assert report["pareto_indices"] == ([0, 1] if installed else [])


def test_phase_spaced_cli_uses_the_declared_orbit_and_exact_mean(tmp_path: Path) -> None:
    """Compare emitted phase seeds and each expected product against an enumerated orbit."""
    require_simulator()
    source, report = tmp_path / "input.json", tmp_path / "report.json"
    source.write_text('{"inputs":[[128,128],[0,256]],"weights":[[128,128]]}', encoding="utf-8")
    installed = bool(shutil.which("yosys") and shutil.which("nextpnr-ecp5"))
    assert main(
        [
            "evidence-packet",
            "sweep",
            str(source),
            "-o",
            str(report),
            "--lengths",
            "8",
            "16",
            "--trials",
            "2",
            "--max-encoder-bias",
            "1",
            "--seed-policies",
            "phase-spaced",
            "shared",
            "separate",
        ]
    ) == (0 if installed else 2)
    data = json.loads(report.read_bytes())
    assert data["seed_model"] == {
        "period": 65535,
        "draws_with_replacement": True,
        "phase_stride": 16383,
    }
    assert [p["seed_policy"] for p in data["points"]] == ["phase-spaced", "shared", "separate"] * 2

    first = 0xACE1
    cycle = [first]
    for _ in range(65534):
        state = cycle[-1]
        cycle.append(((state << 1) & 65535) | ((state & 0xB400).bit_count() & 1))
    assert len(set(cycle)) == 65535 and 0 not in cycle
    index = {state: offset for offset, state in enumerate(cycle)}
    expected_offset = 32766
    threshold_half = (128 * 65535) // 256
    common_count = sum(state < threshold_half for state in cycle)
    both_active = sum(
        left < threshold_half and right < threshold_half
        for left, right in zip(
            cycle, cycle[expected_offset:] + cycle[:expected_offset], strict=True
        )
    )
    expected = {
        "phase-spaced": Fraction(both_active, 65535) - Fraction(1, 4),
        "shared": Fraction(common_count, 65535) - Fraction(1, 4),
        "separate": Fraction(common_count**2, 65535**2) - Fraction(1, 4),
    }
    for point in data["points"]:
        policy = point["seed_policy"]
        budget = point["operation_error_budgets"][0]
        analytical = budget["analytical_seed_expectation"]
        first_case, second_case = analytical["case_signed_errors"]
        assert Fraction(**first_case) == expected[policy]
        assert Fraction(**second_case) == 0
        assert Fraction(**analytical["mean_signed_error"]) == expected[policy] / 2
        assert analytical.get("relative_phase") == {
            "phase-spaced": expected_offset,
            "shared": 0,
        }.get(policy)
        for trade in point["representative_guarantees"]["operations"]:
            if trade["operation"] == "sc.and":
                for evidence in trade["guarantees"]:
                    assert evidence["class"] == "PROBABILISTIC" and evidence["bound"] is None
                    assert "analytical_seed_expectation" in evidence
                    assert "signed_error" in evidence["empirical_error"]
        if policy == "phase-spaced":
            for trial in point["seed_trials"]:
                offsets = [index[seed] for seed in trial["seeds"]]
                assert all(
                    (right - left) % 65535 == 16383 for left, right in zip(offsets, offsets[1:])
                )


def test_seed_phase_sweep_refuses_more_encoders_than_phases() -> None:
    """Reject an impossible all-distinct schedule before compiling any native graph."""
    width = 32768
    workload = DotProductWorkload(((0,) * width,), ((0,) * width,))
    with pytest.raises(ValueError, match="at most 65535 encoders"):
        sweep_stochastic_dot_product(workload, SweepConfig((8,), seed_policies=("phase-spaced",)))


@pytest.mark.parametrize(
    ("inputs", "weights"),
    [
        ([[256], [0], [128]], [[256], [128]]),
        ([[256, 256, 256], [255, 0, 1], [0, 128, 128]], [[256, 256, 256], [0, 256, 128]]),
    ],
)
def test_binary_baseline_compiles_the_same_workload_with_exact_scores(
    tmp_path: Path,
    inputs: list[list[int]],
    weights: list[list[int]],
) -> None:
    """Check endpoint multiplication and widened accumulation in registered FPGA RTL."""
    require_simulator()
    source, target = tmp_path / "input.json", tmp_path / "report.json"
    source.write_text(json.dumps({"inputs": inputs, "weights": weights}), encoding="utf-8")
    installed = bool(shutil.which("yosys") and shutil.which("nextpnr-ecp5"))
    assert main(
        [
            "evidence-packet",
            "sweep",
            str(source),
            "-o",
            str(target),
            "--lengths",
            "16",
            "--trials",
            "2",
            "--seed-policies",
            "separate",
            "--max-encoder-bias",
            "1",
            "--binary-baseline",
        ]
    ) == (0 if installed else 2)
    report = json.loads(target.read_bytes())
    fixed = report["binary_baseline"]
    assert fixed["scores"] == [
        [sum(x * w for x, w in zip(in_, row, strict=True)) for row in weights] for in_ in inputs
    ]
    assert fixed["score_bits"] == (65536 * len(weights[0])).bit_length()
    assert fixed["score_fraction_bits"] == 16
    assert fixed["post_reset_latency_cycles"] == 2
    assert report["points"][0]["post_reset_latency_cycles"] == 32
    assert fixed["power_kind"] == "estimate"
    assert fixed["ir_sha256"] == sha256(fixed["ir"].encode()).hexdigest()
    assert fixed["rtl_sha256"] == sha256(fixed["rtl"].encode()).hexdigest()
    assert "sc.word mul" in fixed["ir"] and "sc.word delay" in fixed["ir"]
    assert fixed["route"]["target"] == report["points"][0]["representative_route"]["target"]
    assert fixed["verdict"] == ("pass" if installed else "undetermined")
    assert fixed["route"]["verdict"] == fixed["verdict"]


def test_compact_stochastic_score_ports_fit_the_ice40_package(tmp_path: Path) -> None:
    """Route the same window scores through a 24-bit interface on the 39-pin device."""
    require_simulator()
    source, target = tmp_path / "input.json", tmp_path / "sweep.json"
    source.write_text('{"inputs":[[256],[128]],"weights":[[256]]}', encoding="utf-8")
    installed = bool(shutil.which("yosys") and shutil.which("nextpnr-ice40"))
    assert main(
        [
            "evidence-packet",
            "sweep",
            str(source),
            "-o",
            str(target),
            "--lengths",
            "8",
            "--trials",
            "2",
            "--seed-policies",
            "separate",
            "--target",
            "ice40",
            "--max-encoder-bias",
            "1",
        ]
    ) == (0 if installed else 2)
    report = json.loads(target.read_bytes())
    (point,) = report["points"]
    route = point["representative_route"]
    interface = route["score_interface"]
    assert interface["port_bits"] == 24 and interface["diagnostic_port_bits"] == 101
    assert interface["verified_rising_edges"] == 37
    assert point["post_reset_latency_cycles"] == 16
    assert sha256(interface["ir"].encode()).hexdigest() == interface["ir_sha256"]
    assert sha256(interface["rtl"].encode()).hexdigest() == interface["rtl_sha256"]
    assert 'sc.output "score_0"' in interface["ir"] and "observe_" not in interface["rtl"]
    if installed:
        assert route["io"] == {"port_bits": 24, "package": "SG48", "package_pins": 39}
        assert route["place_and_route"]["success"]
        assert point["verdict"] == "pass"


def test_measurement_harness_serializes_same_operands_and_reports_trigger_edges(
    tmp_path: Path,
) -> None:
    """Qualify both wrappers with Icarus and bind exact sources to the sweep report."""
    require_simulator()
    workload, output = tmp_path / "workload.json", tmp_path / "sweep.json"
    workload.write_text(
        '{"inputs":[[256,0],[0,256],[128,256]],"weights":[[256,0],[0,256]],"labels":[0,1,1]}',
        encoding="utf-8",
    )
    installed = bool(shutil.which("yosys") and shutil.which("nextpnr-ecp5"))
    assert main(
        [
            "evidence-packet",
            "sweep",
            str(workload),
            "-o",
            str(output),
            "--lengths",
            "8",
            "--trials",
            "2",
            "--seed-policies",
            "separate",
            "--max-encoder-bias",
            "1",
            "--measurement-harness",
        ]
    ) == (0 if installed else 2)
    result = json.loads(output.read_bytes())
    binary = result["binary_baseline"]
    (point,) = result["points"]
    harness = result["measurement_harness"]
    assert harness["evidence"] == "RTL co-simulation"
    assert harness["operand_count"] == 6 and harness["operand_word_bits"] == 9
    assert harness["result_count"] == 2 and harness["result_word_bits"] == 18
    (stochastic,) = harness["stochastic"]
    assert binary["scores"] == [[65536, 0], [0, 65536], [32768, 65536]]
    assert (
        stochastic["core_rtl_sha256"]
        == point["representative_route"]["score_interface"]["rtl_sha256"]
    )
    assert harness["binary"]["core_rtl_sha256"] == binary["rtl_sha256"]
    assert stochastic["busy_cycles"] == 17 and harness["binary"]["busy_cycles"] == 3
    for variant in (harness["binary"], stochastic):
        assert variant["verified_transactions"] == 3
        assert "module sc_dot_measurement" in variant["rtl"]
        assert sha256(variant["rtl"].encode()).hexdigest() == variant["rtl_sha256"]
        assert "SCN_MEASUREMENT_COMPLETE 3" in variant["testbench"]
