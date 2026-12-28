# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Public NIR lowering benchmark provenance

"""Run the real benchmark command and verify its measured producer bindings."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from tests.studio_linked_installation import linked_installation
from tools.host_limits import time_limit

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "src/sc_neurocore/nir_bridge"
BENCHMARK_PATH = ROOT / "benchmarks/bench_nir_graph.py"
PROBE_PATH = ROOT / "benchmarks/_nir_graph_probe.py"
BENCHMARK_RESULT_PATH = ROOT / "benchmarks/results/bench_nir_graph.json"


def _compare_with(baseline: Path, output: Path, *options: str) -> subprocess.CompletedProcess[str]:
    """Run the command once against another source tree and return what it answered."""
    environment = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run(
        [
            sys.executable,
            str(BENCHMARK_PATH),
            "--baseline-root",
            str(baseline),
            "--baseline-ref",
            "earlier-source",
            "--iterations",
            "1",
            "--warmups",
            "0",
            "--output",
            str(output),
            *options,
        ],
        cwd=ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=time_limit(120),
    )


def test_benchmark_command_binds_parser_and_factory_sources(tmp_path: Path) -> None:
    """Bind actual cold-process lowering and FPGA output to its imported sources."""
    output = tmp_path / "lowering.json"
    answer = _compare_with(ROOT, output)
    assert answer.returncode == 0, answer.stderr
    report = json.loads(output.read_text())
    assert report["evidence_class"] == "local_source_refactor_regression"
    assert "--allow-output-change" not in report["commands"]["harness"]
    assert report["comparison"]["generated_output_byte_identical"] is True
    assert "baseline_generated_sha256" not in report["comparison"]
    assert report["comparison"]["total_neurons"] == 8
    assert report["comparison"]["total_synapses"] == 36
    assert report["results"]["candidate"]["sample_count"] == 1
    assert report["results"]["candidate"]["graph_lowering_ns"]["median"] > 0
    for name in (
        "__init__",
        "parser",
        "node_map",
        "execution_metadata",
        "graph_identity",
        "interchange_notes",
    ):
        relative = f"src/sc_neurocore/nir_bridge/{name}.py"
        assert (
            report["source_hashes"][relative]
            == hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        )
    assert report["source_file_count"] == len(report["source_hashes"]) == 15


def test_a_changed_output_is_recorded_only_when_it_is_stated(tmp_path: Path) -> None:
    """An earlier tree that writes another comment is refused, or recorded with both digests."""
    module = "nir_bridge/fpga_weight_rom.py"
    earlier = linked_installation(tmp_path / "earlier", real_files=[module])
    source = earlier / "sc_neurocore" / module
    text = source.read_text(encoding="utf-8")
    assert text.count('f"// Weights ') == 1
    source.write_text(text.replace('f"// Weights ', 'f"// Rows '), encoding="utf-8")

    output = tmp_path / "lowering.json"
    refused = _compare_with(earlier.parent, output)
    assert refused.returncode != 0
    assert "candidate NIR graph differs from baseline: generated_sha256" in refused.stderr
    assert not output.exists()

    recorded = _compare_with(earlier.parent, output, "--allow-output-change")
    assert recorded.returncode == 0, recorded.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    comparison = report["comparison"]
    assert report["evidence_class"] == "local_source_behaviour_change_diagnostics"
    assert "--allow-output-change" in report["commands"]["harness"]
    assert comparison["generated_output_byte_identical"] is False
    assert comparison["generated_sha256"] != comparison["baseline_generated_sha256"]
    # The network has two weight ranges, and each comment is three characters shorter there.
    assert comparison["generated_bytes"] - comparison["baseline_generated_bytes"] == 6
    assert (comparison["total_neurons"], comparison["total_synapses"]) == (8, 36)


def test_benchmark_evidence_is_source_bound_and_names_both_outputs() -> None:
    """Pin the measured parent/candidate fidelity result to its live producers."""
    payload = json.loads(BENCHMARK_RESULT_PATH.read_text(encoding="utf-8"))
    source_paths = sorted(
        set(SOURCE_DIR.glob("neuron_graph*.py"))
        | {
            SOURCE_DIR / f"{name}.py"
            for name in (
                "__init__",
                "parser",
                "node_map",
                "execution_metadata",
                "graph_identity",
                "interchange_notes",
            )
        }
    )
    expected_hashes = {
        path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_paths
    }

    assert payload["benchmark_sha256"] == hashlib.sha256(BENCHMARK_PATH.read_bytes()).hexdigest()
    assert payload["probe_sha256"] == hashlib.sha256(PROBE_PATH.read_bytes()).hexdigest()
    assert payload["source_file_count"] == len(expected_hashes)
    assert payload["source_hashes"] == expected_hashes
    assert payload["evidence_class"] == "local_source_behaviour_change_diagnostics"
    assert payload["configuration"]["iterations"] == 30
    assert payload["configuration"]["warmups"] == 2
    assert payload["results"]["parent"]["sample_count"] == 30
    assert payload["results"]["candidate"]["sample_count"] == 30
    expected_comparison = {
        "generated_output_byte_identical": False,
        "generated_sha256": "5fc5e7f6c792f1b2ef87bbfb7a21e4d297cf7b6a5a1f58d998aa0e6f83461f6d",
        "generated_bytes": 23692,
        "baseline_generated_sha256": "8f8372ca30025762047dabce68fff4736457673e0583195f59efcd6f8339442d",
        "baseline_generated_bytes": 23011,
        "population_count": 2,
        "connection_count": 2,
        "total_neurons": 8,
        "total_synapses": 36,
    }
    assert {key: payload["comparison"][key] for key in expected_comparison} == expected_comparison
