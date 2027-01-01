# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Capability manifest contracts

"""Bind generated inventories, rendered ownership and public counts to their sources."""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator

import pytest

from tools.header_year import FIRST_END_YEAR, dated_text, end_years
from tools.host_limits import time_limit


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_tool() -> Any:
    tool_path = _repo_root() / "tools" / "capability_manifest.py"
    spec = importlib.util.spec_from_file_location("capability_manifest", tool_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_manifest_scans_core_capability_surfaces() -> None:
    """Bind manifest counts to the scanned exports, models, workflows and tests."""
    tool = _load_tool()
    manifest = tool.build_capability_manifest(_repo_root())

    assert manifest["schema_version"] == tool.CAPABILITY_MANIFEST_SCHEMA_VERSION
    assert manifest["generated_from"]["config"] == "tools/capability_manifest.toml"
    assert manifest["project"]["name"] == "sc-neurocore"
    assert manifest["project"]["readme"] == "README.md"
    assert manifest["counts"]["public_api_exports"] == len(manifest["package_exports"])
    assert manifest["counts"]["python_model_classes"] == len(manifest["models"]["python_classes"])
    assert manifest["counts"]["rust_pyo3_model_wrappers"] == len(
        manifest["models"]["rust_pyo3_wrappers"]
    )
    assert "full" in manifest["packaging"]["optional_extras"]
    assert ".github/workflows/ci.yml" in manifest["quality_gates"]["github_workflows"]
    test_files = set(manifest["quality_gates"]["test_files"])
    assert {
        "tests/test_public_api_install_profiles.py",
        "tests/test_public_api_lazy_facades.py",
        "tests/test_public_api_packaged_resources.py",
    } <= test_files
    assert "adex.md" in manifest["models"]["documentation_pages"]


def test_rust_wrapper_scan_includes_modular_binding_siblings(tmp_path: Path) -> None:
    """Include model bindings declared beside the Rust facade."""
    _write_portable_fixture(tmp_path)
    facade = tmp_path / "engine/src/pyo3_neurons.rs"
    binding = tmp_path / "engine/src/bindings/jansen_rit.rs"
    _write_file(
        facade,
        'py_neuron_default!("FacadeModel", PyFacadeModel, FacadeModel);\n',
    )
    _write_file(
        binding,
        '#[pyclass(name = "ModularModel", module = "example")]\nstruct PyModularModel;\n',
    )

    models = _load_tool().build_capability_manifest(tmp_path)["models"]
    assert models["rust_pyo3_wrappers"] == ["FacadeModel", "ModularModel"]


def test_manifest_excludes_codec_bindings_from_model_wrappers() -> None:
    """Keep the production waveform and spike-event codecs out of the model inventory."""
    manifest = _load_tool().build_capability_manifest(_repo_root())

    model_wrappers = set(manifest["models"]["rust_pyo3_wrappers"])
    codec_bindings = {
        "SpikeEventDecoder",
        "SpikeEventEncoder",
        "WaveformLosslessDecoder",
        "WaveformLosslessEncoder",
        "WaveformLosslessGpuEncoder",
    }
    assert not model_wrappers & codec_bindings


def test_rust_model_wrapper_scan_excludes_engine_infrastructure(tmp_path: Path) -> None:
    """Keep engine infrastructure classes out of the model count."""
    _write_portable_fixture(tmp_path)
    facade = tmp_path / "engine/src/pyo3_neurons.rs"
    binding = tmp_path / "engine/src/bindings/infrastructure.rs"
    _write_file(
        facade,
        'py_neuron_default!("ActualModel", PyActualModel, ActualModel);\n',
    )
    _write_file(
        binding,
        "\n".join(
            f'#[pyclass(name = "{name}", module = "example")]\nstruct Py{name};'
            for name in ("BitstreamAverager", "Lfsr16", "NetworkRunner", "SCPNMetrics")
        ),
    )

    models = _load_tool().build_capability_manifest(tmp_path)["models"]
    assert models["rust_pyo3_wrappers"] == ["ActualModel"]


def test_manifest_ignores_commented_rust_wrapper_examples() -> None:
    """Count active Rust declarations while excluding commented examples."""
    tool = _load_tool()
    with _tempdir() as repo:
        _write_portable_fixture(repo)
        _write_file(
            repo / "engine/src/pyo3_neurons.rs",
            "\n".join(
                (
                    '//! #[pyclass(name = "DocExample")] struct PyDocExample;',
                    '// py_neuron_default!("CommentedMacro", PyCommented, Commented);',
                    'py_neuron_default!("ActualMacro", PyActualMacro, ActualMacro);',
                    'py_neuron_default!(\n    "MultilineMacro",\n    PyMultilineMacro,\n    MultilineMacro\n);',
                )
            ),
        )
        _write_file(
            repo / "engine/src/bindings/actual.rs",
            '#[pyclass(\n    name = "ActualClass", module = "example"\n)]\nstruct PyActualClass;\n',
        )

        manifest = tool.build_capability_manifest(repo)

        assert manifest["counts"]["rust_pyo3_model_wrappers"] == 3
        assert manifest["models"]["rust_pyo3_wrappers"] == [
            "ActualClass",
            "ActualMacro",
            "MultilineMacro",
        ]


def test_manifest_validation_rejects_count_drift() -> None:
    """Refuse a model count that disagrees with the manifest list."""
    tool = _load_tool()
    manifest = tool.build_capability_manifest(_repo_root())
    manifest["counts"]["python_model_classes"] += 1

    report = tool.validate_manifest(manifest)

    assert not report["passed"]
    assert "counts.python_model_classes does not match list length" in report["errors"]


def test_generated_outputs_are_current() -> None:
    """Require committed manifest outputs to match current source inventories."""
    tool = _load_tool()

    tool.assert_outputs_current(_repo_root())


def test_readme_snapshot_matches_generated_markdown() -> None:
    """Bind the README inventory block to the generated snapshot."""
    tool = _load_tool()
    readme = (_repo_root() / "README.md").read_text(encoding="utf-8")
    start = "<!-- capability-snapshot:start -->"
    end = "<!-- capability-snapshot:end -->"

    block = readme.split(start, maxsplit=1)[1].split(end, maxsplit=1)[0].strip()

    snapshot = _repo_root() / tool.DEFAULT_MARKDOWN_OUTPUT
    assert block == snapshot.read_text(encoding="utf-8").strip()


def test_markdown_snapshot_is_readme_safe() -> None:
    """Retain ownership comments and evidence boundaries in rendered inventories."""
    tool = _load_tool()
    manifest = tool.build_capability_manifest(_repo_root())
    snapshot = tool.render_markdown_snapshot(manifest)

    # REUSE-IgnoreStart
    assert dated_text(snapshot, FIRST_END_YEAR).splitlines()[:7] == [
        "<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->",
        "<!-- Commercial license available -->",
        "<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->",
        "<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->",
        "<!-- ORCID: 0009-0009-3560-0851 -->",
        "<!-- Contact: www.anulum.li | protoscience@anulum.li -->",
        "<!-- SC-NeuroCore — Capability inventory -->",
    ]
    # REUSE-IgnoreEnd
    assert "do not edit counts by hand" in snapshot
    assert f"| Package version | {manifest['project']['version']} |" in snapshot
    assert "Evidence boundary" in snapshot


def test_the_inventory_keeps_its_year_until_a_count_changes() -> None:
    """The turn of the year is no drift; the first changed count in January names the new year."""
    tool = _load_tool()
    december = datetime(2026, 12, 31, 23, 59, 59, tzinfo=UTC)
    january = datetime(2027, 1, 1, tzinfo=UTC)
    with _tempdir() as repo:
        _write_portable_fixture(repo)
        config = tool.load_config(repo)
        _, markdown_path, readme_path = tool.refresh_outputs(repo, config=config, now=december)
        held = {path: path.read_bytes() for path in (markdown_path, readme_path)}
        assert end_years(held[markdown_path].decode()) == {2026}

        tool.assert_outputs_current(repo, config=config, now=january)
        tool.refresh_outputs(repo, config=config, now=january)
        assert {path: path.read_bytes() for path in held} == held

        (repo / "tests/test_added.py").write_text("", encoding="utf-8")
        with pytest.raises(RuntimeError, match="stale generated snapshot"):
            tool.assert_outputs_current(repo, config=config, now=january)
        tool.refresh_outputs(repo, config=config, now=january)
        assert end_years(markdown_path.read_text(encoding="utf-8")) == {2027}
        assert markdown_path.read_text(encoding="utf-8").strip() in readme_path.read_text(
            encoding="utf-8"
        )
        tool.assert_outputs_current(repo, config=config, now=january)


def test_a_page_is_dated_when_its_counts_change() -> None:
    """The README and a page with a bound count name the year in which a count changed."""
    tool = _load_tool()
    header = (
        "<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->\n"
        "<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->\n\n"
    )
    december = datetime(2026, 12, 31, 23, 59, 59, tzinfo=UTC)
    january = datetime(2027, 1, 1, tzinfo=UTC)
    with _tempdir() as repo:
        pages = (repo / "README.md", _with_bound_page(repo, "test_files"))
        for page in pages:
            page.write_text(header + page.read_text(encoding="utf-8"), encoding="utf-8")
        config = tool.load_config(repo)
        tool.refresh_outputs(repo, config=config, now=december)
        held = [page.read_bytes() for page in pages]
        tool.refresh_outputs(repo, config=config, now=january)
        assert [page.read_bytes() for page in pages] == held

        (repo / "tests/test_added.py").write_text("", encoding="utf-8")
        tool.refresh_outputs(repo, config=config, now=january)
        for page in pages:
            text = page.read_text(encoding="utf-8")
            assert text.startswith(dated_text(header, 2027))
        tool.assert_outputs_current(repo, config=config, now=january)


def test_refresh_outputs_updates_configured_readme_block() -> None:
    """Regenerate configured portable inventories and their README block."""
    tool = _load_tool()
    with _tempdir() as repo:
        _write_portable_fixture(repo)
        config = tool.load_config(repo)

        json_path, markdown_path, readme_path = tool.refresh_outputs(repo, config=config)
        manifest = json.loads(json_path.read_text(encoding="utf-8"))
        readme = (repo / "README.md").read_text(encoding="utf-8")

        assert readme_path == repo / "README.md"
        assert markdown_path == repo / "docs/_generated/capability_snapshot.md"
        assert manifest["project_label"] == "Portable Project"
        assert manifest["counts"]["public_api_exports"] == 1
        assert manifest["counts"]["python_model_classes"] == 1
        assert "### Portable Project Capability Inventory" in readme
        assert "| Portable API exports | 1 |" in readme

        tool.assert_outputs_current(repo, config=config)


def test_cli_writes_valid_manifest_and_markdown() -> None:
    """Exercise CLI generation and validation with explicit output paths."""
    tool_path = _repo_root() / "tools" / "capability_manifest.py"
    with _tempdir() as tmpdir:
        json_path = tmpdir / "capability_manifest.json"
        markdown_path = tmpdir / "capability_snapshot.md"
        result = subprocess.run(
            [
                sys.executable,
                str(tool_path),
                "--repo",
                str(_repo_root()),
                "--output",
                str(json_path),
                "--markdown-output",
                str(markdown_path),
                "--no-readme",
            ],
            capture_output=True,
            text=True,
            timeout=time_limit(120),
            check=False,
        )
        assert result.returncode == 0
        manifest = json.loads(json_path.read_text(encoding="utf-8"))
        assert manifest["schema_version"] == "capability-manifest.v2"
        assert markdown_path.read_text(encoding="utf-8").startswith("<!-- SPDX-License-Identifier")

        validate = subprocess.run(
            [
                sys.executable,
                str(tool_path),
                "--validate",
                str(json_path),
            ],
            capture_output=True,
            text=True,
            timeout=time_limit(120),
            check=False,
        )
        assert validate.returncode == 0


def test_cli_uses_portable_config_and_refreshes_readme() -> None:
    """Use a portable configuration to generate outputs and refresh its README."""
    tool_path = _repo_root() / "tools" / "capability_manifest.py"
    with _tempdir() as repo:
        _write_portable_fixture(repo)

        result = subprocess.run(
            [
                sys.executable,
                str(tool_path),
                "--repo",
                str(repo),
                "--config",
                "tools/capability_manifest.toml",
            ],
            capture_output=True,
            text=True,
            timeout=time_limit(120),
            check=False,
        )

        assert result.returncode == 0, result.stderr
        assert "Refreshed" in result.stdout
        assert (repo / "docs/_generated/capability_manifest.json").exists()
        assert "Portable Project Capability Inventory" in (repo / "README.md").read_text(
            encoding="utf-8"
        )


def _environment_without_git() -> dict[str, str]:
    """Return the environment without the variables that a hook of Git sets."""
    return {name: text for name, text in os.environ.items() if not name.startswith("GIT_")}


def _scan(repo: Path, output: Path) -> subprocess.CompletedProcess[str]:
    """Write the manifest of a repository in a process that no hook of Git has set up."""
    command = [sys.executable, str(_repo_root() / "tools/capability_manifest.py")]
    command += ["--repo", str(repo), "--config", "tools/capability_manifest.toml", "--no-readme"]
    command += ["--output", str(output), "--markdown-output", str(output.with_suffix(".md"))]
    return subprocess.run(
        command,
        env=_environment_without_git(),
        capture_output=True,
        text=True,
        timeout=time_limit(120),
        check=False,
    )


def test_untracked_work_does_not_change_the_counts_until_it_is_staged(tmp_path: Path) -> None:
    """Only the Git index counts, so another contributor's untracked files change nothing.

    Pre-commit hides unstaged edits but leaves untracked files on disk. A committed
    portable repository gains an untracked test, model, workflow, document, Rust
    model binding and subpackage: the manifest and its architecture map stay
    identical. Staged, the files are counted, and the staged subpackage is refused
    as unmapped. Git variables of an enclosing hook, such as ``GIT_INDEX_FILE``,
    are left out so the fixture repository reads its own index.
    """
    environment = _environment_without_git()
    output = tmp_path / "manifest.json"

    def manifest(repo: Path) -> dict[str, Any]:
        """Scan the repository and return its manifest."""
        result = _scan(repo, output)
        assert result.returncode == 0, result.stderr
        found: dict[str, Any] = json.loads(output.read_text(encoding="utf-8"))
        return found

    with _tempdir() as repo:
        _write_portable_fixture(repo)
        _write_file(
            repo / "engine/src/pyo3_neurons.rs",
            'py_neuron_default!("PortableModel", PortableModel);\n',
        )
        _write_file(
            repo / "tools/architecture_map.toml",
            'version = "fixture"\npipeline_stages = []\nbackends = []\ninterfaces = []\n'
            "wire_formats = []\ncross_repo = []\nboundaries = []\n\n"
            '[capabilities.domains]\nmodelling = ["models"]\n\n[capabilities.status]\n',
        )
        identity = ["-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid"]
        for arguments in (
            ["init", "--quiet", "--initial-branch=main"],
            ["add", "--all"],
            [*identity, "commit", "--quiet", "--no-verify", "--message", "Portable fixture"],
        ):
            subprocess.run(
                ["git", *arguments], cwd=repo, env=environment, check=True, timeout=time_limit(60)
            )
        committed = manifest(repo)
        files = (
            "tests/test_foreign.py",
            "src/portable_project/models/foreign.py",
            ".github/workflows/foreign.yml",
            "docs/api/models/foreign.md",
            "engine/src/bindings/foreign.rs",
        )
        package = "src/portable_project/foreign_package/__init__.py"
        for relative in (*files, package):
            text = (
                'py_neuron_default!("ForeignModel", ForeignModel);\n'
                if relative.endswith(".rs")
                else "class ForeignModel:\n    pass\n"
            )
            _write_file(repo / relative, text)
        assert manifest(repo) == committed

        subprocess.run(
            ["git", "add", *files], cwd=repo, env=environment, check=True, timeout=time_limit(60)
        )
        counts = manifest(repo)["counts"]
        for key in (
            "test_files",
            "python_model_source_modules",
            "github_workflows",
            "model_documentation_pages",
            "rust_pyo3_model_wrappers",
        ):
            assert counts[key] == committed["counts"][key] + 1, key

        subprocess.run(
            ["git", "add", package], cwd=repo, env=environment, check=True, timeout=time_limit(60)
        )
        refused = _scan(repo, output)
        assert refused.returncode != 0
        assert "missing a domain: ['foreign_package']" in refused.stderr


@pytest.mark.parametrize(
    ("place", "named"),
    [
        ("repository", ()),
        ("repository", ("--git-dir=.git", "--work-tree=.")),
        ("linked", ()),
    ],
    ids=["own tree", "own tree, named to Git", "linked worktree"],
)
def test_the_check_reads_the_index_as_a_hook_of_every_kind_of_tree(
    tmp_path: Path, place: str, named: tuple[str, ...]
) -> None:
    """Let Git start the check as its hook where it hands the hook nothing, both folders or one.

    A hook of a linked worktree gets ``GIT_DIR`` and no tree, and one of a tree named to
    Git gets both as they were written. A commit that changes no count passes although an
    untracked test lies in the tree; a commit with one more test is refused.
    """
    environment = _environment_without_git() | {
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
    }

    def run(tree: Path, *command: str) -> subprocess.CompletedProcess[str]:
        """Run a command in a tree, with no setting of an enclosing hook or of the user."""
        return subprocess.run(
            command,
            cwd=tree,
            env=environment,
            capture_output=True,
            text=True,
            timeout=time_limit(120),
        )

    repo = tmp_path / "repository"
    _write_portable_fixture(repo)
    _write_file(
        repo / "tools/architecture_map.toml",
        'version = "fixture"\npipeline_stages = []\nbackends = []\ninterfaces = []\n'
        "wire_formats = []\ncross_repo = []\nboundaries = []\n\n"
        '[capabilities.domains]\nmodelling = ["models"]\n\n[capabilities.status]\n',
    )
    tool = (sys.executable, str(_repo_root() / "tools/capability_manifest.py"))
    check = (*tool, "--repo", ".", "--config", "tools/capability_manifest.toml")
    for command in (
        ("git", "init", "--quiet", "--initial-branch=main"),
        ("git", "config", "user.name", "Fixture"),
        ("git", "config", "user.email", "fixture@example.invalid"),
        ("git", "add", "--all"),
        check,
        ("git", "add", "--all"),
        ("git", "commit", "--quiet", "--message", "Portable fixture"),
        ("git", "worktree", "add", "--quiet", "--detach", str(tmp_path / "linked")),
    ):
        done = run(repo, *command)
        assert done.returncode == 0, done.stderr
    hook = repo / ".git/hooks/pre-commit"
    hook.parent.mkdir(exist_ok=True)
    hook.write_bytes(f"#!/bin/sh\nexec {shlex.join((*check, '--check'))}\n".encode())
    hook.chmod(0o755)
    tree = tmp_path / place

    _write_file(tree / "tests/test_foreign.py", "def test_foreign() -> None:\n    pass\n")
    _write_file(tree / "NOTES.md", "# Notes\n")
    run(tree, "git", "add", "NOTES.md")
    unchanged = run(tree, "git", *named, "commit", "--message", "Add notes")
    assert unchanged.returncode == 0, unchanged.stderr

    run(tree, "git", "add", "tests/test_foreign.py")
    counted = run(tree, "git", *named, "commit", "--message", "Add a test")
    assert counted.returncode != 0
    assert "stale" in counted.stdout + counted.stderr


@contextmanager
def _tempdir() -> Iterator[Path]:
    with tempfile.TemporaryDirectory() as directory:
        yield Path(directory)


def _write_file(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_portable_fixture(repo: Path) -> None:
    _write_file(
        repo / "pyproject.toml",
        "\n".join(
            [
                "[project]",
                'name = "portable-project"',
                'version = "1.2.3"',
                'requires-python = ">=3.11"',
                'readme = "README.md"',
                'license = "AGPL-3.0-or-later"',
                "",
                "[project.optional-dependencies]",
                'analysis = ["numpy"]',
                "",
            ]
        ),
    )
    _write_file(
        repo / "README.md",
        "\n".join(
            [
                "# Portable Project",
                "",
                "<!-- capability-snapshot:start -->",
                "stale",
                "<!-- capability-snapshot:end -->",
                "",
            ]
        ),
    )
    _write_file(repo / "src/portable_project/__init__.py", '__all__ = ["PortableModel"]\n')
    _write_file(
        repo / "src/portable_project/models/portable.py",
        "class PortableModel:\n    pass\n",
    )
    _write_file(repo / "docs/api/models/portable.md", "# Portable model\n")
    _write_file(repo / "docs/internal/private.md", "# Private\n")
    _write_file(repo / "tests/test_portable.py", "def test_portable() -> None:\n    assert True\n")
    _write_file(repo / ".github/workflows/ci.yml", "name: CI\non: [push]\njobs: {}\n")
    _write_file(
        repo / "tools/capability_manifest.toml",
        "\n".join(
            [
                'project_label = "Portable Project"',
                'schema_version = "capability-manifest.v1"',
                'exclude_doc_parts = ["internal", "_generated"]',
                "",
                "[paths]",
                'json_output = "docs/_generated/capability_manifest.json"',
                'markdown_output = "docs/_generated/capability_snapshot.md"',
                'package_root = "src/portable_project"',
                'model_sources = "src/portable_project/models"',
                'model_docs = "docs/api/models"',
                'tests_root = "tests"',
                'docs_root = "docs"',
                'workflows_root = ".github/workflows"',
                'rust_wrappers = "engine/src/pyo3_neurons.rs"',
                "",
                "[readme]",
                'path = "README.md"',
                'marker_start = "<!-- capability-snapshot:start -->"',
                'marker_end = "<!-- capability-snapshot:end -->"',
                "",
                "[labels]",
                'public_api_exports = "Portable API exports"',
                "",
            ]
        ),
    )


def test_architecture_map_is_complete_and_uses_locked_vocab() -> None:
    """Match scanned packages to unique architecture entries and allowed statuses."""
    tool = _load_tool()
    repo = _repo_root()
    manifest = tool.build_capability_manifest(repo)

    assert manifest["schema_version"] == "capability-manifest.v2"
    arch = manifest["architecture_map"]
    assert arch["version"].startswith("architecture-map")

    # Pipeline stages carry the I/O + processing-model contract.
    assert arch["pipeline_stages"]
    for stage in arch["pipeline_stages"]:
        assert {"stage", "inputs", "outputs", "processing_model"} <= set(stage)

    # Backend status uses the locked §4.5 vocabulary; dispatch_order is an int.
    backend_status = {"runtime-active", "build-available", "declared"}
    for backend in arch["backends"]:
        assert {"name", "language", "role", "dispatch_order", "status"} <= set(backend)
        assert backend["status"] in backend_status
        assert isinstance(backend["dispatch_order"], int)

    assert all({"kind", "entry"} <= set(i) for i in arch["interfaces"])
    assert all({"name", "schema_ref"} <= set(w) for w in arch["wire_formats"])
    assert all({"sibling", "adapter", "wire_format"} <= set(c) for c in arch["cross_repo"])
    assert {"executed", "bounded", "feasibility_only", "closed"} == set(arch["boundaries"])

    # Every scanned subpackage appears exactly once with locked tier + status vocab.
    package_root = tool.capability_paths(repo, tool.load_config(repo)).package_root
    scanned = {
        entry.name
        for entry in package_root.iterdir()
        if entry.is_dir() and entry.name != "__pycache__" and not entry.name.endswith(".egg-info")
    }
    catalogued = [cap["name"] for cap in arch["capabilities"]]
    assert sorted(catalogued) == sorted(scanned)
    assert len(catalogued) == len(set(catalogued))  # no duplicates

    status_vocab = {"wired", "library-only", "stub", "feasibility-only"}
    for cap in arch["capabilities"]:
        assert {"name", "domain", "tier", "status"} <= set(cap)
        assert cap["tier"] in {"core", "research"}
        assert cap["status"] in status_vocab
    # "wired" is reserved for the on-path spine, so it must not swallow the catalogue.
    wired = [c for c in arch["capabilities"] if c["status"] == "wired"]
    assert 0 < len(wired) < len(catalogued)
    assert any(c["status"] == "feasibility-only" for c in arch["capabilities"])


def test_architecture_map_completeness_gate_rejects_unmapped_subpackage() -> None:
    """Refuse an architecture map that omits a scanned package."""
    import pytest

    tool = _load_tool()
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        (repo / "src" / "pkg" / "alpha").mkdir(parents=True)
        (repo / "src" / "pkg" / "beta").mkdir(parents=True)  # deliberately unmapped
        (repo / "pyproject.toml").write_text(
            '[project]\nname = "pkg"\nversion = "0"\n'
            'requires-python = ">=3.10"\nreadme = "README.md"\nlicense = "X"\n',
            encoding="utf-8",
        )
        (repo / "tools").mkdir()
        (repo / "tools" / "capability_manifest.toml").write_text(
            'project_label = "pkg"\nschema_version = "capability-manifest.v2"\n'
            '[paths]\npackage_root = "src/pkg"\n',
            encoding="utf-8",
        )
        (repo / "tools" / "architecture_map.toml").write_text(
            'version = "architecture-map.v2"\n'
            '[[pipeline_stages]]\nstage = "s"\ninputs = []\noutputs = []\nprocessing_model = "m"\n'
            '[[backends]]\nname = "numpy"\nlanguage = "Python"\nrole = "r"\n'
            'dispatch_order = 0\nstatus = "runtime-active"\n'
            '[[interfaces]]\nkind = "cli"\nentry = "e"\n'
            '[[wire_formats]]\nname = "w"\nschema_ref = "s"\n'
            '[[cross_repo]]\nsibling = "s"\nadapter = "a"\nwire_format = "w"\n'
            "[boundaries]\nexecuted = []\nbounded = []\nfeasibility_only = []\nclosed = []\n"
            '[capabilities.domains]\n"D" = ["alpha"]\n'
            '[capabilities.status]\nalpha = "wired"\n',
            encoding="utf-8",
        )
        with pytest.raises(RuntimeError, match="missing a domain"):
            tool.build_architecture_map(repo)


def test_the_catalogue_count_is_the_registry_the_studio_lists() -> None:
    """Match the manifest catalogue to the model registry used by Studio."""
    from sc_neurocore.neurons.models import _CLASS_TO_MODULE

    manifest = _load_tool().build_capability_manifest(_repo_root())

    assert manifest["models"]["catalogue"] == sorted(_CLASS_TO_MODULE)
    assert manifest["counts"]["studio_catalogue_models"] == len(_CLASS_TO_MODULE)


def test_the_catalogue_is_read_only_from_the_registry_literal(tmp_path: Path) -> None:
    """Read registry declarations without executing their module."""
    tool = _load_tool()
    _write_portable_fixture(tmp_path)
    registry = tmp_path / "src/portable_project/models/__init__.py"
    registry.unlink(missing_ok=True)
    assert tool.build_capability_manifest(tmp_path)["models"]["catalogue"] == []

    _write_file(registry, '"""Models."""\n_OTHER = {"Ignored": "ignored"}\n')
    assert tool.build_capability_manifest(tmp_path)["models"]["catalogue"] == []

    _write_file(
        registry,
        "\n".join(
            (
                "__all__: list[str] = []",
                "_EXTRA = {}",
                '_CLASS_TO_MODULE = {"BetaNeuron": "beta", "AlphaNeuron": "alpha", **_EXTRA}',
            )
        ),
    )
    catalogue = tool.build_capability_manifest(tmp_path)["models"]["catalogue"]
    assert catalogue == ["AlphaNeuron", "BetaNeuron"]


def _with_bound_page(repo: Path, count: str = "studio_catalogue_models") -> Path:
    _write_portable_fixture(repo)
    _write_file(
        repo / "src/portable_project/models/__init__.py",
        '_CLASS_TO_MODULE = {"PortableModel": "portable", "OtherModel": "other"}\n',
    )
    page = repo / "docs/guide.md"
    _write_file(page, f"The catalogue holds <!-- count:{count} -->1<!-- /count --> models.\n")
    return page


@pytest.mark.parametrize(
    ("count", "expected", "label"),
    [
        ("studio_catalogue_models", 2, "Studio catalogue models"),
        ("rust_pyo3_model_wrappers", 0, "Rust PyO3 model wrappers"),
    ],
)
def test_a_bound_count_is_rewritten_and_a_stale_one_fails_the_check(
    count: str, expected: int, label: str
) -> None:
    """Refuse stale bound counts and regenerate them from the actual catalogue."""
    tool = _load_tool()
    with _tempdir() as repo:
        page = _with_bound_page(repo, count=count)
        config = tool.load_config(repo)

        tool.refresh_outputs(repo, config=config, update_readme=False)
        with pytest.raises(RuntimeError, match="stale bound count: docs/guide.md"):
            tool.assert_outputs_current(repo, config=config)
        assert "-->1<!--" in page.read_text(encoding="utf-8")

        tool.refresh_outputs(repo, config=config)
        assert page.read_text(encoding="utf-8") == (
            f"The catalogue holds <!-- count:{count} -->{expected}<!-- /count --> models.\n"
        )
        tool.assert_outputs_current(repo, config=config)
        assert f"| {label} | {expected} |" in (repo / "README.md").read_text(encoding="utf-8")


def test_a_binding_to_a_count_the_manifest_lacks_is_refused() -> None:
    """Refuse documentation that binds a count absent from the manifest."""
    tool = _load_tool()
    with _tempdir() as repo:
        _with_bound_page(repo, count="no_such_count")
        with pytest.raises(
            RuntimeError, match="docs/guide.md binds an unknown count: no_such_count"
        ):
            tool.refresh_outputs(repo, config=tool.load_config(repo))


def test_the_published_studio_pages_bind_the_catalogue_count() -> None:
    """Require Studio guide pages to bind the current catalogue count."""
    manifest = _load_tool().build_capability_manifest(_repo_root())
    binding = (
        "<!-- count:studio_catalogue_models -->"
        f"{manifest['counts']['studio_catalogue_models']}<!-- /count -->"
    )
    for page in ("docs/guides/studio.md", "docs/tutorials/studio_quickstart.md"):
        assert binding in (_repo_root() / page).read_text(encoding="utf-8"), page
