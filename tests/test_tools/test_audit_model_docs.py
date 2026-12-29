# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Model documentation audit tests

"""Tests for ``tools/audit_model_docs.py`` identity, descriptor, and CLI contracts."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
from tools.host_limits import time_limit

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "tools/audit_model_docs.py"


def _load_tool() -> ModuleType:
    """Import ``tools/audit_model_docs.py`` as an isolated module object."""
    spec = importlib.util.spec_from_file_location("audit_model_docs", TOOL)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write(path: Path, text: str) -> None:
    """Create parent directories and write UTF-8 text to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_manifest_counts_doc_tests_and_benchmark_evidence(tmp_path: Path) -> None:
    """A complete model module with doc sections, test, and benchmark reports PASS."""
    tool = _load_tool()
    repo = tmp_path
    _write(
        repo / "src/sc_neurocore/neurons/models/example_model.py",
        '"""Example source."""\n\n'
        "class ExampleModel:\n"
        "    def __init__(self, tau: float = 10.0, threshold: float = 1.0):\n"
        "        pass\n",
    )
    _write(
        repo / "docs/api/models/example_model.md",
        "# Example Model\n\n"
        "Source: src/sc_neurocore/neurons/models/example_model.py\n\n"
        "## Equation\nDynamics update rule.\n\n"
        "## Parameters\nParameter table.\n\n"
        "## Defaults\nDefault values.\n\n"
        "## Benchmarks\nPerformance evidence.\n\n"
        "## Verification\nValidated by tests.\n",
    )
    _write(repo / "tests/test_model_example_model.py", "def test_example_model():\n    pass\n")
    _write(repo / "benchmarks/results/bench_example_model.json", "{}\n")

    manifest = tool.build_manifest(repo, timestamp="2026-04-30T120000Z")

    assert manifest["schema_version"] == tool.SCHEMA_VERSION
    assert manifest["counts"]["source_models"] == 1
    assert manifest["counts"]["doc_pages"] == 1
    assert manifest["counts"]["status"] == {"PASS": 1}
    entry = manifest["entries"][0]
    assert entry["source"]["classes"] == ["ExampleModel"]
    assert entry["source"]["init_parameters"] == {"ExampleModel": ["tau", "threshold"]}
    assert entry["status"] == "PASS"
    assert entry["missing"] == []


def test_manifest_surfaces_missing_evidence_and_orphan_docs(tmp_path: Path) -> None:
    """Missing tests, missing benchmarks, and genuinely unmapped docs stay fail-closed."""
    tool = _load_tool()
    repo = tmp_path
    _write(
        repo / "src/sc_neurocore/neurons/models/thin_model.py",
        "class ThinModel:\n    pass\n",
    )
    _write(repo / "docs/api/models/thin_model.md", "# Thin Model\n\nParameters only.\n")
    _write(repo / "docs/api/models/unmapped_network.md", "# Unmapped Network\n")

    manifest = tool.build_manifest(repo, timestamp="2026-04-30T120000Z")
    entry = manifest["entries"][0]

    assert entry["status"] == "NEEDS_TEST"
    assert "has_tests" in entry["missing"]
    assert "has_benchmark_artifact" in entry["missing"]
    assert "docs/api/models/unmapped_network.md" in manifest["orphan_doc_pages"]


def test_markdown_report_keeps_machine_and_human_gates_separate(tmp_path: Path) -> None:
    """Markdown rendering preserves append-only framing and human biological review gate."""
    del tmp_path
    tool = _load_tool()
    manifest = {
        "generated_at": "2026-04-30T120000Z",
        "counts": {
            "source_models": 1,
            "doc_pages": 1,
            "orphan_doc_pages": 0,
            "status": {"NEEDS_TEST": 1},
        },
        "entries": [
            {
                "model": "thin_model",
                "status": "NEEDS_TEST",
                "missing": ["has_tests"],
                "doc": {"path": "docs/api/models/thin_model.md"},
                "tests": [],
                "benchmark_artifacts": [],
            }
        ],
        "orphan_doc_pages": [],
    }

    report = tool.render_markdown(manifest)

    assert "append-only audit evidence" in report
    assert "biological interpretation before status promotion" in report
    assert "`thin_model`" in report


def test_outputs_are_timestamped(tmp_path: Path) -> None:
    """Manifest outputs embed the sanitised timestamp in both JSON and Markdown filenames."""
    tool = _load_tool()
    manifest = {
        "generated_at": "2026-04-30T120000Z",
        "counts": {
            "source_models": 0,
            "doc_pages": 0,
            "orphan_doc_pages": 0,
            "status": {},
        },
        "entries": [],
        "orphan_doc_pages": [],
    }

    json_path, md_path = tool.write_manifest_outputs(
        manifest,
        tmp_path,
        "2026-04-30T120000Z",
    )

    assert json_path.name == "model_doc_audit_2026_04_30T120000Z.json"
    assert md_path.name == "model_doc_audit_2026_04_30T120000Z.md"
    assert json_path.exists()
    assert md_path.exists()


def test_review_batch_filters_status_and_limits_entries() -> None:
    """Focused review batches filter by status and respect the entry limit."""
    tool = _load_tool()
    manifest = {
        "generated_at": "2026-04-30T120000Z",
        "entries": [
            {
                "model": "needs_benchmark_model",
                "status": "NEEDS_BENCHMARK",
                "missing": ["has_benchmark_artifact"],
                "doc": {"path": "docs/api/models/needs_benchmark_model.md"},
            },
            {
                "model": "needs_test_model",
                "status": "NEEDS_TEST",
                "missing": ["has_tests"],
                "doc": {"path": "docs/api/models/needs_test_model.md"},
            },
            {
                "model": "pass_model",
                "status": "PASS",
                "missing": [],
                "doc": {"path": "docs/api/models/pass_model.md"},
            },
        ],
    }

    report = tool.render_review_batch(manifest, statuses=["needs_test"], limit=1)

    assert "Filter: `NEEDS_TEST`" in report
    assert "`needs_test_model`" in report
    assert "`needs_benchmark_model`" not in report
    assert "Add or map behavioural/parity tests before prose promotion." in report


def test_review_batch_filters_missing_evidence_key() -> None:
    """Focused review batches restrict entries to rows missing every requested rubric key."""
    tool = _load_tool()
    manifest = {
        "generated_at": "2026-04-30T120000Z",
        "entries": [
            {
                "model": "missing_source_link",
                "status": "NEEDS_TEST",
                "missing": ["has_source_link", "has_tests"],
                "doc": {"path": "docs/api/models/missing_source_link.md"},
            },
            {
                "model": "missing_tests_only",
                "status": "NEEDS_TEST",
                "missing": ["has_tests"],
                "doc": {"path": "docs/api/models/missing_tests_only.md"},
            },
        ],
    }

    report = tool.render_review_batch(manifest, missing=["has_source_link"], limit=10)

    assert "Missing evidence: `has_source_link`" in report
    assert "`missing_source_link`" in report
    assert "`missing_tests_only`" not in report


def test_write_review_batch_output_uses_status_slug(tmp_path: Path) -> None:
    """Review batch output filenames encode timestamp, status slug, and missing-key slug."""
    tool = _load_tool()
    manifest = {
        "generated_at": "2026-04-30T120000Z",
        "entries": [
            {
                "model": "thin_model",
                "status": "NEEDS_DOC_EVIDENCE",
                "missing": ["has_equation_section"],
                "doc": {"path": "docs/api/models/thin_model.md"},
            }
        ],
    }

    path = tool.write_review_batch_output(
        manifest,
        tmp_path,
        "2026-04-30T120000Z",
        statuses=["NEEDS_DOC_EVIDENCE"],
        missing=["has_equation_section"],
        limit=10,
    )

    assert (
        path.name == "model_doc_batch_2026_04_30T120000Z_needs_doc_evidence_has_equation_section.md"
    )
    assert "`thin_model`" in path.read_text(encoding="utf-8")


def test_review_batch_rejects_unknown_status() -> None:
    """Unknown status names are rejected with an ArgumentTypeError."""
    tool = _load_tool()
    manifest = {"generated_at": "2026-04-30T120000Z", "entries": []}

    with pytest.raises(Exception, match="unknown audit status"):
        tool.render_review_batch(manifest, statuses=["MISSING"], limit=10)


def test_review_batch_rejects_unknown_missing_key() -> None:
    """Unknown rubric keys are rejected with an ArgumentTypeError."""
    tool = _load_tool()
    manifest = {"generated_at": "2026-04-30T120000Z", "entries": []}

    with pytest.raises(Exception, match="unknown missing-evidence key"):
        tool.render_review_batch(manifest, missing=["not_a_rubric_key"], limit=10)


def test_review_batch_rejects_non_positive_limit_and_handles_empty_matches() -> None:
    """Batch limits below 1 raise an error and zero-match filters render a placeholder row."""
    tool = _load_tool()
    manifest = {"generated_at": "2026-04-30T120000Z", "entries": []}

    with pytest.raises(Exception, match="--batch-limit must be at least 1"):
        tool.render_review_batch(manifest, limit=0)

    empty = tool.render_review_batch(manifest, statuses=["NEEDS_DOC_PAGE"], limit=5)
    assert "No matching entries." in empty


def test_default_timestamp_uses_live_utc_and_refuses_blank(tmp_path: Path) -> None:
    """Omitting timestamp produces a live UTC ISO stamp rather than a frozen 2026-04-30 literal."""
    tool = _load_tool()
    manifest = tool.build_manifest(tmp_path)

    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{6}Z", manifest["generated_at"])
    assert manifest["generated_at"] != "2026-04-30T000000Z"

    with pytest.raises(ValueError, match="timestamp must be a non-empty string"):
        tool.build_manifest(tmp_path, timestamp="   ")


def test_reexports_and_deprecated_aliases_do_not_inflate_catalogue(tmp_path: Path) -> None:
    """Classless re-export and compatibility-alias modules are reported separately."""
    tool = _load_tool()
    repo = tmp_path
    _write(
        repo / "src/sc_neurocore/neurons/models/__init__.py",
        '"""Package init."""\n',
    )
    _write(
        repo / "src/sc_neurocore/neurons/models/canonical_map.py",
        '"""Canonical map neuron."""\nclass SCCanonicalMapNeuron:\n    pass\n',
    )
    _write(
        repo / "src/sc_neurocore/neurons/models/legacy_alias_neuron.py",
        '"""Deprecated compatibility alias."""\n'
        "from sc_neurocore.neurons.models.canonical_map import SCCanonicalMapNeuron\n"
        "LegacyAliasNeuron = SCCanonicalMapNeuron\n"
        '__all__ = ["LegacyAliasNeuron"]\n',
    )
    _write(
        repo / "src/sc_neurocore/neurons/models/reexported_lif.py",
        '"""Catalogue re-export."""\n'
        "from sc_neurocore.neurons.stochastic_lif import StochasticLIFNeuron\n"
        '__all__ = ["StochasticLIFNeuron"]\n',
    )
    _write(repo / "docs/api/models/legacy_alias.md", "# LegacyAliasNeuron compatibility alias\n")

    sources = tool.discover_sources(repo / "src/sc_neurocore/neurons/models")
    reexports = tool.discover_reexports(repo / "src/sc_neurocore/neurons/models")
    assert [s.stem for s in sources] == ["canonical_map"]
    assert {r.stem: r.kind for r in reexports} == {
        "legacy_alias_neuron": "deprecated_alias",
        "reexported_lif": "reexport",
    }

    manifest = tool.build_manifest(repo, timestamp="2026-12-02T110000Z")
    assert manifest["counts"]["source_models"] == 1
    assert manifest["counts"]["reexport_modules"] == 2
    assert manifest["orphan_doc_pages"] == []
    assert manifest["classified_doc_pages"] == [
        {
            "path": "docs/api/models/legacy_alias.md",
            "classification": "reexport_alias_page",
            "targets": ["src/sc_neurocore/neurons/models/legacy_alias_neuron.py"],
        }
    ]
    md = tool.render_markdown(manifest)
    assert "## Re-export and Compatibility Alias Modules" in md
    assert "## Classified Non-Primary Documentation Pages" in md


def test_descriptor_resolution_exact_doc_specificity_and_word_boundaries(tmp_path: Path) -> None:
    """Descriptors resolve multi-entry tests and exact doc slugs without short-stem false positives."""
    tool = _load_tool()
    repo = tmp_path
    _write(
        repo / "src/sc_neurocore/neurons/models/astrocyte.py",
        "class AstrocyteModel:\n    pass\n",
    )
    _write(
        repo / "src/sc_neurocore/neurons/models/astrocyte_adapter.py",
        "class AstrocyteNeuron:\n    pass\n",
    )
    _write(
        repo / "src/sc_neurocore/neurons/models/mat.py",
        "class MATNeuron:\n    pass\n",
    )
    for stem in ("astrocyte", "astrocyte_adapter", "mat"):
        _write(
            repo / f"docs/api/models/{stem}.md",
            f"# {stem}\nSource: src/sc_neurocore/neurons/models/{stem}.py\n"
            "## Equation\n## Parameters\n## Defaults\n## Benchmarks\n## Verification\n",
        )
    # Companion SC doc page backed by a second descriptor on mat.py
    _write(repo / "docs/api/models/sc_mat_companion.md", "# SCMatCompanionNeuron\n")
    _write(
        repo / "src/sc_neurocore/neurons/model_descriptors/AstrocyteNeuron.toml",
        '[metadata]\nname = "AstrocyteNeuron"\nclass_name = "AstrocyteNeuron"\nmodule = "astrocyte_adapter"\n'
        '[documentation]\nslug = "models/astrocyte_adapter"\n'
        '[validation]\nevidence = "tests/nested/test_custom_parity.py::test_ok; tests/missing_does_not_count.py; ../escape.py"\n'
        '[reproducibility]\nbenchmark = "benchmarks/results/custom_astro_bench.json; benchmarks/results/absent.json"\n',
    )
    _write(
        repo / "src/sc_neurocore/neurons/model_descriptors/SCMatCompanionNeuron.toml",
        '[metadata]\nname = "SCMatCompanionNeuron"\nclass_name = "MATNeuron"\nmodule = "mat"\n'
        '[documentation]\nslug = "models/sc_mat_companion"\n',
    )
    _write(repo / "tests/nested/test_custom_parity.py", "def test_ok():\n    pass\n")
    # Unrelated matrix test & benchmark must NOT match short stem 'mat'!
    _write(repo / "tests/test_matrix_multiply.py", "def test_matrix():\n    pass\n")
    _write(repo / "benchmarks/results/bench_matrix_ops.json", "{}\n")
    _write(repo / "benchmarks/results/custom_astro_bench.json", "{}\n")
    # AST-imported renamed test for astrocyte.py (and syntax-error test skipped cleanly)
    _write(
        repo / "tests/test_renamed_astro_check.py",
        "from sc_neurocore.neurons.models.astrocyte import AstrocyteModel\n"
        "import sc_neurocore.neurons.models.astrocyte\n",
    )
    _write(repo / "tests/test_broken_syntax.py", "from sc_neurocore.neurons.models.mat import (\n")
    # Non-primary doc pages: Rust engine model, retained SC python source, secondary model page
    _write(repo / "engine/src/neurons/population/brunel_network.rs", "// rust model\n")
    _write(
        repo / "docs/api/models/brunel_network.md",
        "# BrunelNetwork\nModule: `engine/src/neurons/population/brunel_network.rs`\n",
    )
    _write(
        repo / "src/sc_neurocore/neurons/sc_izhikevich.py", "class SCIzhikevichNeuron:\n    pass\n"
    )
    _write(
        repo / "docs/api/models/izhikevich.md",
        "# SCIzhikevichNeuron\nSource: `src/sc_neurocore/neurons/sc_izhikevich.py`\n",
    )
    _write(
        repo / "docs/api/models/astrocyte_alt.md",
        "# Astrocyte Alt\nSource: `src/sc_neurocore/neurons/models/astrocyte.py`\n",
    )

    manifest = tool.build_manifest(repo, timestamp="2026-12-02T110000Z")
    by_model = {entry["model"]: entry for entry in manifest["entries"]}

    # astrocyte_adapter matches its own page (never stolen by astrocyte.md), nested descriptor test & benchmark
    adapter = by_model["astrocyte_adapter"]
    assert adapter["doc"]["path"] == "docs/api/models/astrocyte_adapter.md"
    assert adapter["tests"] == ["tests/nested/test_custom_parity.py"]
    assert adapter["benchmark_artifacts"] == ["benchmarks/results/custom_astro_bench.json"]
    assert adapter["status"] == "PASS"

    # astrocyte picks up its renamed AST-imported test
    assert "tests/test_renamed_astro_check.py" in by_model["astrocyte"]["tests"]

    # short stem 'mat' does NOT falsely match test_matrix_multiply.py or bench_matrix_ops.json
    mat = by_model["mat"]
    assert mat["tests"] == []
    assert mat["benchmark_artifacts"] == []
    assert mat["status"] == "NEEDS_TEST"
    assert mat["companion_doc_pages"] == ["docs/api/models/sc_mat_companion.md"]

    # Classified non-primary pages and zero false orphans
    classified_map = {
        row["path"]: row["classification"] for row in manifest["classified_doc_pages"]
    }
    assert classified_map == {
        "docs/api/models/astrocyte_alt.md": "secondary_model_page",
        "docs/api/models/brunel_network.md": "rust_engine_model",
        "docs/api/models/izhikevich.md": "retained_sc_companion",
        "docs/api/models/sc_mat_companion.md": "retained_sc_companion",
    }
    assert manifest["orphan_doc_pages"] == []


def test_cli_main_check_json_and_batch_modes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI main handles default UTC timestamps, --json, --batch-status, and fail-closed --check."""
    tool = _load_tool()
    repo = tmp_path / "repo"
    out_dir = tmp_path / "out"
    _write(
        repo / "src/sc_neurocore/neurons/models/sample_model.py",
        "class SampleModel:\n    pass\n",
    )

    rc_fail = tool.main(
        [
            "--repo",
            str(repo),
            "--out-dir",
            str(out_dir),
            "--batch-status",
            "NEEDS_DOC_PAGE",
            "--check",
        ]
    )
    assert rc_fail == 1
    out_text = capsys.readouterr().out
    assert "Wrote " in out_text
    assert len(list(out_dir.glob("model_doc_audit_*.json"))) == 1
    assert len(list(out_dir.glob("model_doc_batch_*_needs_doc_page_*.md"))) == 1

    # Complete all evidence and verify --check --json succeeds with exit code 0
    _write(
        repo / "docs/api/models/sample_model.md",
        "# SampleModel\nSource: src/sc_neurocore/neurons/models/sample_model.py\n"
        "## Equation\n## Parameters\n## Defaults\n## Benchmarks\n## Verification\n",
    )
    _write(repo / "tests/test_sample_model.py", "def test_sample():\n    pass\n")
    _write(repo / "benchmarks/results/bench_sample_model.json", "{}\n")

    rc_pass = tool.main(
        [
            "--repo",
            str(repo),
            "--out-dir",
            str(out_dir),
            "--timestamp",
            "2026-12-02T120000Z",
            "--json",
            "--check",
        ]
    )
    assert rc_pass == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["generated_at"] == "2026-12-02T120000Z"
    assert parsed["counts"]["status"] == {"PASS": 1}


def test_real_repository_resolves_renamed_tests_reexports_and_non_primary_docs() -> None:
    """Running the audit on the live SC-NeuroCore checkout resolves known identities and stays fail-closed."""
    tool = _load_tool()
    manifest = tool.build_manifest(REPO, timestamp="2026-12-02T120000Z")
    by_model = {entry["model"]: entry for entry in manifest["entries"]}
    reexports = {item["stem"]: item["kind"] for item in manifest["reexport_modules"]}

    # Classless re-exports and deprecated aliases are classified separately
    assert reexports["hybrid_fisher_posner_lif"] == "reexport"
    assert reexports["stochastic_lif"] == "reexport"
    assert reexports["kilinc_bhatt_map_neuron"] == "deprecated_alias"
    for stem in ("hybrid_fisher_posner_lif", "stochastic_lif", "kilinc_bhatt_map_neuron"):
        assert stem not in by_model

    # Renamed and descriptor-linked tests resolve cleanly
    assert "tests/test_bertram_phantom_native_parity.py" in by_model["bertram_phantom"]["tests"]
    assert "tests/test_larter_breakspear_native_parity.py" in by_model["larter_breakspear"]["tests"]
    assert (
        "tests/test_larter_breakspear_native_parity.py"
        in by_model["sc_decoupled_adaptation_ion_mass"]["tests"]
    )
    assert by_model["astrocyte_adapter"]["doc"]["path"] == "docs/api/models/astrocyte_adapter.md"

    # Every model module has its reference page
    assert [stem for stem, entry in by_model.items() if "has_doc_page" in entry["missing"]] == []
    assert (
        by_model["sc_six_state_thalamocortical"]["doc"]["path"]
        == "docs/api/models/sc_six_state_thalamocortical.md"
    )
    assert by_model["sc_six_state_thalamocortical"]["tests"]

    # Previously misclassified non-primary pages resolve with zero false orphans
    assert manifest["orphan_doc_pages"] == []
    classified_kinds = manifest["counts"]["classified_doc_page_kinds"]
    assert classified_kinds["rust_engine_model"] >= 20
    assert classified_kinds["retained_sc_companion"] >= 4


def test_rendering_truncation_and_edge_cases(tmp_path: Path) -> None:
    """Markdown truncation, benchmark-only batch guidance, descriptor edge cases, and CLI script invocation work."""
    tool = _load_tool()

    # Synthetic manifest exercising >75 needs-review, >100 classified, >100 orphan truncation
    entries = [
        {
            "model": f"model_{i:03d}",
            "status": "NEEDS_BENCHMARK",
            "missing": ["has_benchmark_artifact"],
            "doc": {"path": f"docs/api/models/model_{i:03d}.md"},
            "tests": [f"tests/test_model_{i:03d}.py"],
            "benchmark_artifacts": [],
        }
        for i in range(80)
    ]
    manifest = {
        "schema": tool.SCHEMA_VERSION,
        "generated_at": "2026-12-02T120000Z",
        "repo_root": str(tmp_path),
        "counts": {
            "source_models": 80,
            "reexport_modules": 0,
            "doc_pages": 210,
            "classified_doc_pages": 105,
            "classified_doc_page_kinds": {"rust_engine_model": 105},
            "orphan_doc_pages": 105,
            "status": {"NEEDS_BENCHMARK": 80},
        },
        "entries": entries,
        "reexport_modules": [],
        "classified_doc_pages": [
            {
                "path": f"docs/api/models/rs_{i:03d}.md",
                "classification": "rust_engine_model",
                "targets": [f"engine/src/neurons/rs_{i:03d}.rs"],
                "rationale": "Rust-native model.",
            }
            for i in range(105)
        ],
        "orphan_doc_pages": [f"docs/api/models/orphan_{i:03d}.md" for i in range(105)],
    }
    report_md = tool.render_markdown(manifest)
    assert "5 more entries in JSON manifest" in report_md
    assert "5 more in JSON manifest" in report_md
    batch_md = tool.render_review_batch(manifest, statuses=("NEEDS_BENCHMARK",), limit=2)
    assert "Add benchmark evidence or attach existing artefact mapping." in batch_md

    # Descriptor edge cases via public build_manifest: blank evidence tokens, missing doc slug, descriptor-only page
    repo = tmp_path / "edge_repo"
    _write(repo / "src/sc_neurocore/neurons/models/alpha.py", "class AlphaNeuron:\n    pass\n")
    _write(repo / "tests/test_alpha.py", "def test_a():\n    pass\n")
    _write(
        repo / "src/sc_neurocore/neurons/model_descriptors/alpha_no_slug.toml",
        'id = "alpha_no_slug"\n'
        '[implementation]\npython_module = "sc_neurocore.neurons.models.alpha"\n'
        '[validation]\nevidence = " ; ; tests/test_alpha.py::test_a ; "\n',
    )
    _write(
        repo / "src/sc_neurocore/neurons/model_descriptors/external_only.toml",
        'id = "external_only"\n[documentation]\nslug = "models/external_only"\n',
    )
    _write(repo / "docs/api/models/alpha.md", "# Alpha\n")
    _write(repo / "docs/api/models/external_only.md", "# External Only\n")
    edge_manifest = tool.build_manifest(repo, timestamp="2026-12-02T120000Z")
    by_model = {entry["model"]: entry for entry in edge_manifest["entries"]}
    assert by_model["alpha"]["tests"] == ["tests/test_alpha.py"]
    classified_paths = {
        p["path"]: p["classification"] for p in edge_manifest["classified_doc_pages"]
    }
    assert classified_paths["docs/api/models/external_only.md"] == "retained_sc_companion"

    # Real script entry point execution
    proc = subprocess.run(
        [sys.executable, str(REPO / "tools/audit_model_docs.py"), "--help"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(600),
    )
    assert proc.returncode == 0
    assert "--out-dir" in proc.stdout


def _descriptor_only_test_repo(repo: Path, evidence: str) -> Path:
    """Write a model whose page and benchmark are complete and whose only test evidence is a descriptor."""
    _write(repo / "src/sc_neurocore/neurons/models/zeta_model.py", "class ZetaModel:\n    pass\n")
    _write(
        repo / "docs/api/models/zeta_model.md",
        "# ZetaModel\nSource: src/sc_neurocore/neurons/models/zeta_model.py\n"
        "## Equation\n## Parameters\n## Defaults\n## Benchmarks\n## Verification\n",
    )
    _write(repo / "benchmarks/results/bench_zeta_model.json", "{}\n")
    _write(repo / "README.md", "# Repository\n")
    _write(
        repo / "tests/evidence/test_parity_checks.py",
        "class TestParity:\n    def test_ok(self):\n        pass\n\n    def helper(self):\n        pass\n\n\n"
        "def test_plain():\n    pass\n\n\ndef _load_tool():\n    pass\n\n\n"
        "class Helper:\n    def test_x(self):\n        pass\n\n\n"
        "class TestWithInit:\n    def __init__(self):\n        pass\n\n    def test_y(self):\n        pass\n\n\n"
        "class TestWithNew:\n    def __new__(cls):\n        return super().__new__(cls)\n\n"
        "    def test_z(self):\n        pass\n\n\n"
        "class TestOptOut:\n    __test__ = False\n\n    def test_file_exists(self):\n        pass\n\n\n"
        "def test_switched_off():\n    pass\n\n\ntest_switched_off.__test__ = False\n",
    )
    _write(repo / "tests/evidence/test_broken_parity.py", "def test_x(:\n")
    _write(repo / "tests/evidence/test_helpers_only.py", "def _helper():\n    pass\n")
    _write(
        repo / "tests/evidence/test_module_off.py",
        "__test__ = False\n\n\ndef test_a():\n    pass\n",
    )
    _write(
        repo / "tests/evidence/test_empty_class.py",
        "class TestEmpty:\n    def helper(self):\n        pass\n",
    )
    _write(
        repo / "tests/evidence/test_fixture_only.py",
        "import pytest\n\n\n@pytest.fixture\ndef test_resource():\n    return 1\n\n\n"
        "class TestHolder:\n    @pytest.fixture()\n    def test_inner(self):\n        return 2\n",
    )
    _write(
        repo / "tests/evidence/test_unverifiable.py",
        "import functools\n\nimport pytest\nfrom pytest import fixture as resource\n\n\n"
        "@resource\ndef test_aliased():\n    return 1\n\n\n"
        "@resource()\ndef test_aliased_called():\n    return 2\n\n\n"
        "class HelperBase:\n    def __init__(self):\n        pass\n\n\n"
        "class TestInherited(HelperBase):\n    def test_q(self):\n        pass\n\n\n"
        "@functools.lru_cache\ndef test_wrapped():\n    pass\n\n\n"
        "@pytest.mark.parametrize('value', [1, 2])\ndef test_marked(value):\n    pass\n",
    )
    _write(
        repo / "tests/evidence/test_rebound.py",
        "import pytest\n\nFLAG = False\n\n\n"
        "def test_removed():\n    pass\n\n\ntest_removed = None\n\n\n"
        "def test_resource():\n    return 1\n\n\ntest_resource = pytest.fixture(test_resource)\n\n\n"
        "def test_deleted():\n    pass\n\n\ndel test_deleted\n\n\n"
        "@pytest.fixture\ndef test_redefined():\n    return 1\n\n\n"
        "def test_redefined():\n    pass\n\n\n"
        "def test_global():\n    pass\n\n\n"
        "def _drop():\n    global test_global\n    test_global = None\n\n\n_drop()\n\n\n"
        "class TestAssigned:\n    __init__ = lambda self: None\n\n    def test_a(self):\n        pass\n\n\n"
        "class TestMethods:\n    def test_kept(self):\n        pass\n\n"
        "    def test_dropped(self):\n        pass\n\n    test_dropped = None\n\n\n"
        "class TestFlagged:\n    def test_b(self):\n        pass\n\n\nTestFlagged.__test__ = FLAG\n\n\n"
        "class TestExternal:\n    def test_case(self):\n        pass\n\n\nTestExternal.test_case = None\n\n\n"
        "class TestExternalInit:\n    def test_case(self):\n        pass\n\n\n"
        "TestExternalInit.__init__ = lambda self: None\n\n\n"
        "class TestOuter:\n    class TestInner:\n        def test_a(self):\n            pass\n\n\n"
        "TestOuter.TestInner.test_a = None\n",
    )
    _write(
        repo / "tests/evidence/star_source.py", '__all__ = ["test_before"]\ntest_before = None\n'
    )
    _write(
        repo / "tests/evidence/test_star_rebind.py",
        "def test_before():\n    pass\n\n\nfrom star_source import *\n",
    )
    _write(
        repo / "tests/evidence/test_nested_optout.py",
        "class TestOuter:\n    class TestInner:\n        def test_case(self):\n            assert __file__\n\n\n"
        "TestOuter.TestInner.__test__ = False\n",
    )
    _write(
        repo / "tests/evidence/test_binding_forms.py",
        "import os.path\nimport json as decoder\nfrom math import tau, pi as half_turn\n\n"
        "alpha = 1\nbeta: int = 2\nalpha += 3\nfor gamma, *delta in []:\n    pass\n"
        "with open(__file__) as epsilon:\n    pass\n"
        "try:\n    pass\nexcept ValueError as zeta:\n    pass\nexcept KeyError:\n    pass\n"
        "match alpha:\n    case [eta, *theta]:\n        pass\n    case [_, *_]:\n        pass\n"
        "    case {'k': iota, **kappa}:\n        pass\n    case {'k': 1}:\n        pass\n"
        "    case lam:\n        pass\n"
        "if (mu := 1):\n    def nu(x=(xi := 2), *, y=(omicron := 3), v):\n        rho = 4\n"
        "class Pi(sigma := object, metaclass=(tau2 := type)):\n    upsilon = 5\n"
        "phi = lambda w=(chi := 6): w\ndel alpha\n\n\n"
        "def test_after_every_binding_form():\n    pass\n",
    )
    _write(
        repo / "tests/evidence/test_computed_optout.py",
        "__test__ = bool([])\n\n\ndef test_hidden():\n    pass\n",
    )
    _write(
        repo / "tests/evidence/test_true_flags.py",
        "__test__ = True\n\n\ndef test_kept():\n    pass\n\n\ntest_kept.__test__ = True\n",
    )
    _write(
        repo / "src/sc_neurocore/neurons/model_descriptors/zeta_model.toml",
        '[metadata]\nname = "ZetaModel"\nclass_name = "ZetaModel"\nmodule = "zeta_model"\n'
        f'[validation]\nevidence = "{evidence}"\n',
    )
    return repo


@pytest.mark.parametrize(
    ("evidence", "counted"),
    [
        ("README.md", False),
        ("src/sc_neurocore/neurons/models/zeta_model.py", False),
        ("tests/evidence/test_missing_file.py", False),
        ("tests/evidence/test_broken_parity.py", False),
        ("tests/evidence/test_parity_checks.py::", False),
        ("tests/evidence/test_parity_checks.py::test_absent", False),
        ("tests/evidence/test_parity_checks.py::TestParity::test_absent", False),
        ("tests/evidence/test_parity_checks.py::test_plain::test_nested", False),
        ("../tests/evidence/test_parity_checks.py", False),
        ("tests/evidence/test_parity_checks.py::_load_tool", False),
        ("tests/evidence/test_parity_checks.py::Helper", False),
        ("tests/evidence/test_parity_checks.py::Helper::test_x", False),
        ("tests/evidence/test_parity_checks.py::TestParity::helper", False),
        ("tests/evidence/test_parity_checks.py::TestWithInit::test_y", False),
        ("tests/evidence/test_parity_checks.py::TestWithNew::test_z", False),
        ("tests/evidence/test_parity_checks.py::TestOptOut::test_file_exists", False),
        ("tests/evidence/test_parity_checks.py::test_switched_off", False),
        ("tests/evidence/test_helpers_only.py", False),
        ("tests/evidence/test_empty_class.py", False),
        ("tests/evidence/test_empty_class.py::TestEmpty", False),
        ("tests/evidence/test_fixture_only.py", False),
        ("tests/evidence/test_fixture_only.py::test_resource", False),
        ("tests/evidence/test_fixture_only.py::TestHolder", False),
        ("tests/evidence/test_fixture_only.py::TestHolder::test_inner", False),
        ("tests/evidence/test_unverifiable.py::test_aliased", False),
        ("tests/evidence/test_unverifiable.py::test_aliased_called", False),
        ("tests/evidence/test_unverifiable.py::TestInherited", False),
        ("tests/evidence/test_unverifiable.py::TestInherited::test_q", False),
        ("tests/evidence/test_unverifiable.py::test_wrapped", False),
        ("tests/evidence/test_unverifiable.py::test_marked", True),
        ("tests/evidence/test_rebound.py::test_removed", False),
        ("tests/evidence/test_rebound.py::test_resource", False),
        ("tests/evidence/test_rebound.py::test_deleted", False),
        ("tests/evidence/test_rebound.py::test_redefined", True),
        ("tests/evidence/test_rebound.py::test_global", False),
        ("tests/evidence/test_rebound.py::TestAssigned", False),
        ("tests/evidence/test_rebound.py::TestAssigned::test_a", False),
        ("tests/evidence/test_rebound.py::TestMethods", True),
        ("tests/evidence/test_rebound.py::TestMethods::test_kept", True),
        ("tests/evidence/test_rebound.py::TestMethods::test_dropped", False),
        ("tests/evidence/test_rebound.py::TestFlagged::test_b", False),
        ("tests/evidence/test_rebound.py::TestExternal", False),
        ("tests/evidence/test_rebound.py::TestExternal::test_case", False),
        ("tests/evidence/test_rebound.py::TestExternalInit", False),
        ("tests/evidence/test_rebound.py::TestOuter", False),
        ("tests/evidence/test_rebound.py::TestOuter::TestInner::test_a", False),
        ("tests/evidence/test_star_rebind.py::test_before", False),
        ("tests/evidence/test_nested_optout.py", False),
        ("tests/evidence/test_nested_optout.py::TestOuter", False),
        ("tests/evidence/test_nested_optout.py::TestOuter::TestInner::test_case", False),
        ("tests/evidence/test_binding_forms.py", True),
        ("tests/evidence/test_binding_forms.py::test_after_every_binding_form", True),
        ("tests/evidence/test_computed_optout.py", False),
        ("tests/evidence/test_computed_optout.py::test_hidden", False),
        ("tests/evidence/test_true_flags.py", True),
        ("tests/evidence/test_true_flags.py::test_kept", True),
        ("tests/evidence/test_module_off.py", False),
        ("tests/evidence/test_module_off.py::test_a", False),
        ("tests/evidence/test_parity_checks.py", True),
        ("tests/evidence/test_parity_checks.py::test_plain", True),
        ("tests/evidence/test_parity_checks.py::test_plain[case-1]", False),
        ("tests/evidence/test_parity_checks.py::TestParity::test_ok", True),
        ("tests/evidence/test_parity_checks.py::TestParity", True),
    ],
)
def test_cli_check_counts_only_real_test_files_and_selectors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], evidence: str, counted: bool
) -> None:
    """A descriptor's evidence is a test only when it names a real test file and an existing test.

    README.md, a source file, a missing or unparsable file, an empty selector, a selector the file
    does not define, a selector of a helper, a non-test class or method, a class with ``__init__``
    or ``__new__``, a ``__test__ = False`` opt-out, and a file without collectable tests leave the
    model NEEDS_TEST, and ``--check`` fails closed with exit status 1. So do a fixture named
    ``test_*`` under any alias, a decorator other than a ``pytest.mark`` marker, a class with
    base classes, a class selector without collectable tests and a parametrised id, which cannot
    be checked statically; a ``pytest.mark``-decorated test still counts. A name counts by its
    final binding: rebinding it to a value or a fixture, ``del``, a ``global`` rewrite, a star
    import, an assigned constructor, an attribute of the class assigned after its definition (a
    chained ``__test__`` of a nested class included) and a computed or false ``__test__`` all
    leave it uncounted, while a later plain definition
    replaces an earlier fixture, and a module that binds names in every other form keeps its test.
    """
    tool = _load_tool()
    repo = _descriptor_only_test_repo(tmp_path / "repo", evidence)

    rc = tool.main(
        [
            "--repo",
            str(repo),
            "--out-dir",
            str(tmp_path / "out"),
            "--timestamp",
            "2026-12-02T120000Z",
            "--json",
            "--check",
        ]
    )

    (entry,) = json.loads(capsys.readouterr().out)["entries"]
    expected = [evidence.partition("::")[0]] if counted else []
    assert entry["tests"] == expected
    assert entry["status"] == ("PASS" if counted else "NEEDS_TEST")
    assert rc == (0 if counted else 1)


def test_descriptor_refs_skip_blank_absolute_and_escaping_entries_and_count_repeats_once(
    tmp_path: Path,
) -> None:
    """Blank, absolute and escaping references are ignored, and a repeated reference counts once."""
    tool = _load_tool()
    repo = _descriptor_only_test_repo(
        tmp_path / "repo",
        "tests/evidence/test_parity_checks.py; tests/evidence/test_parity_checks.py::test_plain",
    )
    descriptor = repo / "src/sc_neurocore/neurons/model_descriptors/zeta_model.toml"
    descriptor.write_text(
        descriptor.read_text(encoding="utf-8")
        + '[reproducibility]\nbenchmark = " ; /etc/hosts; ../outside.json; '
        'benchmarks/results/bench_zeta_model.json; benchmarks/results/bench_zeta_model.json"\n',
        encoding="utf-8",
    )

    (entry,) = tool.build_manifest(repo, timestamp="2026-12-02T120000Z")["entries"]

    assert entry["tests"] == ["tests/evidence/test_parity_checks.py"]
    assert entry["benchmark_artifacts"] == ["benchmarks/results/bench_zeta_model.json"]
