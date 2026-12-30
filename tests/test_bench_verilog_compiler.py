# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Equation-to-Verilog benchmark evidence tests

"""Validate committed compiler evidence and the real reduced benchmark CLI."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import cast

from benchmarks import bench_verilog_compiler as benchmark
from tools.benchmark_evidence_gate import committed_source_hash_failures
from tools.host_limits import time_limit


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "benchmarks/results/bench_verilog_compiler.json"
REFERENCE = ROOT / "docs/api/compiler.md"
TUTORIAL = ROOT / "docs/tutorials/33_equation_to_verilog.md"
#: Every recorded case, with the label of its row in the compiler reference.
EXPECTED_CASES = {
    "initial_state_map_registered": "Partial initial state with powers, registered",
    "initial_state_map_folded": "Partial initial state with powers, folded",
    "held_state_rk4_registered": "Held-state RK4 registered",
    "power_literal_map_registered": "Constant power map registered",
    "power_dynamic_map_registered": "Dynamic power map registered",
    "rsqrt_map_registered": "Reciprocal square-root map registered",
    "hypot_map_registered": "Euclidean norm map registered",
    "euler_registered": "Euler registered",
    "round_map_registered": "Ties-to-even round map registered",
    "heaviside_map_registered": "Heaviside map registered",
    "rk4_registered": "RK4 registered",
    "substep_rk4_registered": "Four-substep RK4 registered",
    "escape_rate_registered": "Escape-rate registered",
    "euler_folded_parameter_port": "Euler folded with parameter port",
    "sqrt_map_registered": "Square-root map registered",
    "nearest_half_map_registered": "Negative half-LSB nearest map registered",
    "atan2_map_registered": "Quadrant-aware angle map registered",
    "softplus_exp_euler_registered": "Softplus exponential Euler registered",
    "wide_dpi_neuron_registered": "DPI Neuron Q32.32, Verilog",
    "wide_dpi_neuron_c": "DPI Neuron Q32.32, C",
    "wide_dpi_neuron_rust": "DPI Neuron Q32.32, Rust",
    "wide_medvedev_map_registered": "Medvedev Map Q32.32, Verilog",
    "wide_medvedev_map_c": "Medvedev Map Q32.32, C",
    "wide_medvedev_map_rust": "Medvedev Map Q32.32, Rust",
    "wide_morris_lecar_registered": "Morris–Lecar Q32.32, Verilog",
    "wide_morris_lecar_c": "Morris–Lecar Q32.32, C",
    "wide_morris_lecar_rust": "Morris–Lecar Q32.32, Rust",
    "wide_escape_rate_registered": "Escape Rate Q32.32, Verilog",
    "wide_escape_rate_c": "Escape Rate Q32.32, C",
    "wide_escape_rate_rust": "Escape Rate Q32.32, Rust",
    "wide_poisson_registered": "Poisson Q32.32, Verilog",
    "wide_poisson_c": "Poisson Q32.32, C",
    "wide_poisson_rust": "Poisson Q32.32, Rust",
}


def _mapping(value: object) -> dict[str, object]:
    """Narrow a known JSON mapping at an evidence boundary."""
    assert isinstance(value, dict)
    return cast(dict[str, object], value)


def _payload(path: Path = ARTIFACT) -> dict[str, object]:
    """Load one compiler benchmark payload."""
    return cast(dict[str, object], json.loads(path.read_text(encoding="utf-8")))


_TIMING_ROW = re.compile(
    r"^\| (?P<label>[^|]+?) \| (?P<median>[0-9.]+) ms \|(?: (?P<lines>[0-9]+) \|)?$"
)


def _timing_rows(path: Path, heading: str) -> list[tuple[str, str, int | None]]:
    """Return the timing rows of one documentation table.

    Parameters
    ----------
    path : Path
        The Markdown page.
    heading : str
        The heading line of the section that holds the table.

    Returns
    -------
    list[tuple[str, str, int | None]]
        Each row's label, median text in milliseconds and output lines, when the table has them.
    """
    section = path.read_text(encoding="utf-8").split(heading, maxsplit=1)[1]
    rows = []
    for line in section.split("\n#", maxsplit=1)[0].splitlines():
        match = _TIMING_ROW.match(line)
        if match:
            lines = match["lines"]
            rows.append((match["label"], match["median"], int(lines) if lines else None))
    return rows


def test_committed_evidence_discloses_loaded_host_scope() -> None:
    """The artifact cannot be mistaken for isolated production evidence."""
    payload = _payload()
    isolation = _mapping(payload["isolation"])
    workload = _mapping(payload["workload"])

    assert payload["schema_version"] == 1
    assert payload["evidence_class"] == "local_regression"
    assert payload["working_directory"] == "repository_root"
    assert isolation["classification"] == "loaded_host"
    assert isolation["exclusive_core_reserved"] is False
    assert isolation["other_heavy_jobs_running"] in {"yes", "no", "unknown"}
    assert isolation["other_heavy_jobs_note"] != "not disclosed"
    assert workload["sampling"] == "round_robin_rotating_start"
    assert workload["timed_region"] == "compiler_call_only"
    assert "not promotion-grade" in cast(str, payload["interpretation"])


def test_committed_evidence_binds_every_compiler_source() -> None:
    """Every recorded source digest matches the measured source snapshot."""
    hashes = _mapping(_payload()["source_sha256"])

    assert set(hashes) == set(benchmark.SOURCE_PATHS)
    assert not committed_source_hash_failures(
        ARTIFACT,
        repo_root=ROOT,
        source_hash_paths={path: f"source_sha256.{path}" for path in hashes},
    )


def test_committed_cases_have_complete_deterministic_samples() -> None:
    """Every public workload retains timings and stable output identities."""
    payload = _payload()
    cases = _mapping(payload["cases"])
    workload = _mapping(payload["workload"])
    samples = cast(int, workload["samples_per_case"])

    assert set(cases) == set(EXPECTED_CASES)
    for raw_row in cases.values():
        row = _mapping(raw_row)
        assert len(cast(list[int], row["samples_ns"])) == samples
        assert cast(float, row["minimum_ms"]) <= cast(float, row["median_ms"])
        assert cast(float, row["median_ms"]) <= cast(float, row["maximum_ms"])
        assert len(cast(str, row["output_sha256"])) == 64
        assert cast(int, row["output_lines"]) > 0


def test_committed_scope_rejects_false_polyglot_comparison() -> None:
    """The artifact names Python as authority and makes no stub timing claim."""
    scope = _mapping(_payload()["implementation_scope"])

    assert scope["authority"] == "python_equation_codegen"
    assert scope["targets"] == ["Verilog", "C", "Rust"]
    assert scope["cross_language_comparison"] is False
    reason = cast(str, scope["reason"])
    for language in ("Go", "Julia", "Mojo", "Rust"):
        assert language in reason
    assert "non-executable" in reason
    assert "generated stubs" in reason


def test_reduced_cli_executes_real_compiler_paths(tmp_path: Path) -> None:
    """The CLI writes valid source-bound evidence without patched compiler calls."""
    output = tmp_path / "compiler.json"
    command = [
        sys.executable,
        "benchmarks/bench_verilog_compiler.py",
        "--samples",
        "2",
        "--warmup",
        "1",
        "--json",
        str(output),
        "--other-heavy-jobs-running",
        "unknown",
        "--other-heavy-jobs-note",
        "focused test execution",
    ]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=time_limit(60),
    )
    payload = _payload(output)

    context = _mapping(payload["measurement_context"])
    assert context["cpu_model"] and context["architecture"]
    assert context["operating_system"] and context["python_version"] and context["numpy_version"]
    logical_cpu_count = context["logical_cpu_count"]
    assert isinstance(logical_cpu_count, int) and logical_cpu_count > 0
    assert "host" not in context
    memory = context["ram_bytes"]
    assert isinstance(memory, int) and memory > 0
    assert context["production_rerun_requirement"]
    assert completed.returncode == 0
    assert set(_mapping(payload["cases"])) == set(EXPECTED_CASES)
    assert _mapping(payload["workload"])["samples_per_case"] == 2
    assert set(_mapping(payload["source_sha256"])) == set(benchmark.SOURCE_PATHS)


def test_the_compiler_reference_quotes_every_recorded_median() -> None:
    """Each reference row names one recorded case and gives its median and its output lines."""
    cases = _mapping(_payload()["cases"])
    recorded = {}
    for name, label in EXPECTED_CASES.items():
        case = _mapping(cases[name])
        recorded[label] = (f"{cast(float, case['median_ms']):.6f}", case["output_lines"])
    rows = _timing_rows(REFERENCE, "### 7.1 Loaded-host compiler timings")

    assert len(rows) == len(EXPECTED_CASES)
    assert {label: (median, lines) for label, median, lines in rows} == recorded


def test_the_tutorial_quotes_the_reference_medians() -> None:
    """Each tutorial row repeats the reference row of the same workload."""
    reference = {
        label: median
        for label, median, _ in _timing_rows(REFERENCE, "### 7.1 Loaded-host compiler timings")
    }
    rows = _timing_rows(TUTORIAL, "## 10. Measured local compiler timings")

    assert rows
    for label, median, _ in rows:
        assert reference.get(label) == median, label


def test_both_pages_name_the_host_of_the_record() -> None:
    """The sentence below each table names the processor and Python that the record holds."""
    host = _mapping(_payload()["host"])
    family = re.search(r"i\d-\w+|E5-\w+", cast(str, host["cpu_model"]))
    assert family is not None
    for page, heading in (
        (REFERENCE, "### 7.1 Loaded-host compiler timings"),
        (TUTORIAL, "## 10. Measured local compiler timings"),
    ):
        section = page.read_text(encoding="utf-8").split(heading, 1)[1]
        sentence = " ".join(
            section.split("The run used ", 1)[1].split("The affinity", 1)[0].split()
        )
        assert family[0] in sentence, page
        assert f"{host['logical_cpu_count']} logical CPUs" in sentence, page
        assert f"Python {host['python']}." in sentence, page
