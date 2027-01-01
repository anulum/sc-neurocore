#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — capability manifest generator

"""Generate the public capability manifest from repository sources.

The manifest is intentionally derived from static files instead of imported
modules. That keeps it deterministic in CI and avoids optional dependency
side effects while still giving README, docs, and release tooling one source
of truth for public capability counts.

A documentation page states a count by binding it rather than writing it:
``<!-- count:studio_catalogue_models -->185<!-- /count -->`` names a manifest
count, and regeneration rewrites the number between the markers. ``--check``
fails when a bound number is stale or names a count the manifest does not have,
so a page cannot keep a figure the catalogue has outgrown.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import tomllib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.header_year import settled_text, write_edited, write_settled


CAPABILITY_MANIFEST_SCHEMA_VERSION = "capability-manifest.v2"
DEFAULT_ARCHITECTURE_MAP = Path("tools/architecture_map.toml")
DEFAULT_JSON_OUTPUT = Path("docs/_generated/capability_manifest.json")
DEFAULT_MARKDOWN_OUTPUT = Path("docs/_generated/capability_snapshot.md")
DEFAULT_CONFIG = Path("tools/capability_manifest.toml")
DEFAULT_README = Path("README.md")
DEFAULT_MARKER_START = "<!-- capability-snapshot:start -->"
DEFAULT_MARKER_END = "<!-- capability-snapshot:end -->"
DOC_COUNT_BINDING = re.compile(r"<!-- count:([a-z0-9_]+) -->(.*?)<!-- /count -->")

# Engine infrastructure and codec bindings do not belong in the model inventory.
_RUST_PYO3_NON_MODEL_CLASSES = frozenset(
    {
        "BitstreamAverager",
        "Lfsr16",
        "NetworkRunner",
        "SCPNMetrics",
        "SpikeEventDecoder",
        "SpikeEventEncoder",
        "WaveformLosslessDecoder",
        "WaveformLosslessEncoder",
        "WaveformLosslessGpuEncoder",
    }
)


def _default_labels() -> dict[str, str]:
    """Return stable public labels for README and docs snapshots."""
    return {
        "version": "Package version",
        "public_api_exports": "Public API exports",
        "python_model_source_modules": "Python model source modules",
        "python_model_classes": "Python model classes",
        "studio_catalogue_models": "Studio catalogue models",
        "model_documentation_pages": "Model documentation pages",
        "rust_pyo3_model_wrappers": "Rust PyO3 model wrappers",
        "optional_extras": "Optional extras",
        "test_files": "Python test files",
        "public_documentation_pages": "Public documentation pages",
        "github_workflows": "GitHub Actions workflows",
    }


@dataclass(frozen=True)
class CapabilityManifestConfig:
    """Portable configuration for repository capability inventory."""

    project_label: str
    schema_version: str
    json_output: Path
    markdown_output: Path
    readme_path: Path
    readme_marker_start: str
    readme_marker_end: str
    package_root: Path
    model_sources: Path
    model_docs: Path
    tests_root: Path
    docs_root: Path
    workflows_root: Path
    rust_wrappers: Path
    exclude_doc_parts: tuple[str, ...]
    labels: dict[str, str]
    source_path: Path | None


@dataclass(frozen=True)
class CapabilityPaths:
    """Repository paths scanned by the manifest builder."""

    repo: Path
    pyproject: Path
    package_root: Path
    models_root: Path
    model_docs_root: Path
    tests_root: Path
    docs_root: Path
    workflows_root: Path
    pyo3_wrappers: Path


def load_config(repo: Path, config_path: Path | None = None) -> CapabilityManifestConfig:
    """Load portable manifest config with SC-NeuroCore-compatible defaults."""
    repo = repo.resolve()
    raw: dict[str, Any] = {}
    path = repo / (config_path or DEFAULT_CONFIG)
    if path.exists():
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    paths = raw.get("paths", {})
    readme = raw.get("readme", {})
    labels = _default_labels()
    labels.update({str(key): str(value) for key, value in raw.get("labels", {}).items()})
    return CapabilityManifestConfig(
        project_label=str(raw.get("project_label", "SC-NeuroCore")),
        schema_version=str(raw.get("schema_version", CAPABILITY_MANIFEST_SCHEMA_VERSION)),
        json_output=Path(paths.get("json_output", DEFAULT_JSON_OUTPUT.as_posix())),
        markdown_output=Path(paths.get("markdown_output", DEFAULT_MARKDOWN_OUTPUT.as_posix())),
        readme_path=Path(readme.get("path", DEFAULT_README.as_posix())),
        readme_marker_start=str(readme.get("marker_start", DEFAULT_MARKER_START)),
        readme_marker_end=str(readme.get("marker_end", DEFAULT_MARKER_END)),
        package_root=Path(paths.get("package_root", "src/sc_neurocore")),
        model_sources=Path(paths.get("model_sources", "src/sc_neurocore/neurons/models")),
        model_docs=Path(paths.get("model_docs", "docs/api/models")),
        tests_root=Path(paths.get("tests_root", "tests")),
        docs_root=Path(paths.get("docs_root", "docs")),
        workflows_root=Path(paths.get("workflows_root", ".github/workflows")),
        rust_wrappers=Path(paths.get("rust_wrappers", "engine/src/pyo3_neurons.rs")),
        exclude_doc_parts=tuple(
            str(part) for part in raw.get("exclude_doc_parts", ["internal", "_generated"])
        ),
        labels=labels,
        source_path=_relative_config_path(path, repo) if path.exists() else None,
    )


def _relative_config_path(path: Path, repo: Path) -> Path:
    try:
        return path.resolve().relative_to(repo)
    except ValueError:
        return path.resolve()


def capability_paths(repo: Path, config: CapabilityManifestConfig) -> CapabilityPaths:
    """Return canonical manifest scan roots."""
    return CapabilityPaths(
        repo=repo,
        pyproject=repo / "pyproject.toml",
        package_root=repo / config.package_root,
        models_root=repo / config.model_sources,
        model_docs_root=repo / config.model_docs,
        tests_root=repo / config.tests_root,
        docs_root=repo / config.docs_root,
        workflows_root=repo / config.workflows_root,
        pyo3_wrappers=repo / config.rust_wrappers,
    )


def _research_tier_packages(pyproject: dict[str, Any]) -> set[str]:
    """Return wheel-excluded subpackage names (the research tier).

    Derived from ``[tool.setuptools.packages.find] exclude`` so the tier label
    tracks the packaging source of truth rather than a hand-maintained list.
    """
    exclude = (
        pyproject.get("tool", {})
        .get("setuptools", {})
        .get("packages", {})
        .get("find", {})
        .get("exclude", [])
    )
    research: set[str] = set()
    for entry in exclude:
        parts = str(entry).split(".")
        if len(parts) >= 2 and parts[0] == "sc_neurocore" and parts[1] != "*":
            research.add(parts[1])
    return research


def build_architecture_map(
    repo: Path, config: CapabilityManifestConfig | None = None
) -> dict[str, Any]:
    """Build the architecture-map block (SYSTEM_MAP §3-9) for the manifest.

    Curated structure (pipeline / backends / interfaces / wire-formats /
    cross-repo / boundaries) is read verbatim from ``tools/architecture_map.toml``;
    the capability catalogue is the real subpackage scan joined to that file's
    domain map (a subpackage missing from the map is a hard error, so the
    catalogue can never silently drift from the tree). Status is the override
    where one is declared, else tier-derived (core -> wired, research ->
    library-only). The fleet-ratified PUBLIC vocabulary only; SOTA stays private.

    Parameters
    ----------
    repo : Path
        Repository root.
    config : CapabilityManifestConfig | None, default=None
        Loaded configuration; defaults are loaded when omitted.

    Returns
    -------
    dict[str, Any]
        The ``architecture_map`` block.

    Raises
    ------
    RuntimeError
        If a scanned subpackage is unmapped, or a mapped package is absent.
    """
    repo = repo.resolve()
    config = config or load_config(repo)
    raw = tomllib.loads((repo / DEFAULT_ARCHITECTURE_MAP).read_text(encoding="utf-8"))
    paths = capability_paths(repo, config)
    research = _research_tier_packages(_load_pyproject(paths.pyproject))

    indexed = _index_listing(paths.package_root)
    scanned = sorted(
        entry.name
        for entry in paths.package_root.iterdir()
        if entry.is_dir()
        and entry.name != "__pycache__"
        and not entry.name.endswith(".egg-info")
        and (indexed is None or any(path.startswith(entry.name + "/") for path in indexed))
    )
    domains: dict[str, list[str]] = raw["capabilities"]["domains"]
    status_override: dict[str, str] = raw["capabilities"]["status"]
    package_domain = {pkg: domain for domain, pkgs in domains.items() for pkg in pkgs}

    unmapped = [pkg for pkg in scanned if pkg not in package_domain]
    if unmapped:
        raise RuntimeError(f"architecture_map: subpackages missing a domain: {unmapped}")
    absent = sorted(pkg for pkg in package_domain if pkg not in scanned)
    if absent:
        raise RuntimeError(f"architecture_map: mapped packages absent from the tree: {absent}")

    capabilities = []
    for pkg in scanned:
        tier = "research" if pkg in research else "core"
        status = status_override.get(pkg, "library-only")
        capabilities.append(
            {"name": pkg, "domain": package_domain[pkg], "tier": tier, "status": status}
        )

    return {
        "version": raw["version"],
        "pipeline_stages": raw["pipeline_stages"],
        "capabilities": capabilities,
        "backends": raw["backends"],
        "interfaces": raw["interfaces"],
        "wire_formats": raw["wire_formats"],
        "cross_repo": raw["cross_repo"],
        "boundaries": raw["boundaries"],
    }


def build_capability_manifest(
    repo: Path, config: CapabilityManifestConfig | None = None
) -> dict[str, Any]:
    """Build a deterministic capability manifest for public surfaces."""
    repo = repo.resolve()
    config = config or load_config(repo)
    paths = capability_paths(repo, config)
    pyproject = _load_pyproject(paths.pyproject)
    public_exports = _public_exports(paths.package_root / "__init__.py")
    python_model_sources = _python_model_sources(paths.models_root, repo=repo)
    python_model_classes = _python_model_classes(paths.models_root, repo=repo)
    catalogue_models = _catalogue_models(paths.models_root / "__init__.py")
    rust_pyo3_wrappers = (
        _rust_pyo3_wrapper_names(paths.pyo3_wrappers) if paths.pyo3_wrappers.exists() else []
    )
    extras = _project_extras(pyproject)
    package_data_key = paths.package_root.name
    workflows = _workflow_files(paths.workflows_root, repo=repo)
    tests = _python_files(paths.tests_root, repo=repo)
    docs_pages = _markdown_docs(paths.docs_root, repo=repo, exclude_parts=config.exclude_doc_parts)
    model_docs = _markdown_docs(
        paths.model_docs_root,
        repo=repo,
        exclude_parts=config.exclude_doc_parts,
        display_root=paths.model_docs_root,
    )

    manifest: dict[str, Any] = {
        "SPDX-License-Identifier": "AGPL-3.0-or-later",
        "schema_version": config.schema_version,
        "project_label": config.project_label,
        "generated_from": {
            "config": str(config.source_path)
            if config.source_path is not None
            else "built-in defaults",
            "generator": "tools/capability_manifest.py",
        },
        "project": {
            "name": pyproject["project"]["name"],
            "version": pyproject["project"]["version"],
            "requires_python": pyproject["project"]["requires-python"],
            "readme": pyproject["project"]["readme"],
            "license": pyproject["project"]["license"],
        },
        "labels": config.labels,
        "counts": {
            "public_api_exports": len(public_exports),
            "python_model_source_modules": len(python_model_sources),
            "python_model_classes": len(python_model_classes),
            "studio_catalogue_models": len(catalogue_models),
            "model_documentation_pages": len(model_docs),
            "rust_pyo3_model_wrappers": len(rust_pyo3_wrappers),
            "optional_extras": len(extras),
            "test_files": len(tests),
            "public_documentation_pages": len(docs_pages),
            "github_workflows": len(workflows),
        },
        "package_exports": public_exports,
        "models": {
            "python_source_modules": python_model_sources,
            "python_classes": python_model_classes,
            "catalogue": catalogue_models,
            "documentation_pages": model_docs,
            "rust_pyo3_wrappers": rust_pyo3_wrappers,
        },
        "packaging": {
            "optional_extras": extras,
            "shipped_package_data": pyproject.get("tool", {})
            .get("setuptools", {})
            .get("package-data", {})
            .get(package_data_key, []),
        },
        "quality_gates": {
            "test_files": tests,
            "github_workflows": workflows,
        },
        "documentation": {
            "public_pages": docs_pages,
        },
        "evidence_boundary": (
            "Counts are file-system and static-source inventory only; benchmark, "
            "coverage, hardware, and scientific-fidelity claims remain governed by "
            "their dedicated evidence artefacts."
        ),
    }
    if (repo / DEFAULT_ARCHITECTURE_MAP).exists():
        manifest["architecture_map"] = build_architecture_map(repo, config)
    return manifest


def render_markdown_snapshot(manifest: dict[str, Any]) -> str:
    """Render a compact public snapshot for README and PyPI reuse."""
    counts = manifest["counts"]
    project = manifest["project"]
    labels = manifest.get("labels", _default_labels())
    rows = [
        (labels["version"], project["version"]),
        (labels["public_api_exports"], counts["public_api_exports"]),
        (labels["python_model_source_modules"], counts["python_model_source_modules"]),
        (labels["python_model_classes"], counts["python_model_classes"]),
        (labels["studio_catalogue_models"], counts["studio_catalogue_models"]),
        (labels["model_documentation_pages"], counts["model_documentation_pages"]),
        (labels["rust_pyo3_model_wrappers"], counts["rust_pyo3_model_wrappers"]),
        (labels["optional_extras"], counts["optional_extras"]),
        (labels["test_files"], counts["test_files"]),
        (labels["public_documentation_pages"], counts["public_documentation_pages"]),
        (labels["github_workflows"], counts["github_workflows"]),
    ]
    lines = [
        "<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->",
        "<!-- Commercial license available -->",
        "<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->",
        "<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->",
        "<!-- ORCID: 0009-0009-3560-0851 -->",
        "<!-- Contact: www.anulum.li | protoscience@anulum.li -->",
        "<!-- SC-NeuroCore — Capability inventory -->",
        "<!-- Generated by tools/capability_manifest.py; do not edit counts by hand. -->",
        "",
        f"### {manifest.get('project_label', 'Project')} Capability Inventory",
        "",
        "| Surface | Current inventory |",
        "|---|---:|",
    ]
    lines.extend(f"| {label} | {value} |" for label, value in rows)
    lines.extend(
        [
            "",
            (
                "Evidence boundary: this snapshot is a static inventory. Performance, "
                "coverage, hardware, and scientific-fidelity claims require their own "
                "committed evidence artefacts."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def refresh_readme_block(
    repo: Path,
    snapshot: str,
    *,
    config: CapabilityManifestConfig,
    now: datetime | None = None,
) -> Path:
    """Refresh the README block bounded by configured markers; a change at ``now`` dates the page."""
    readme_path = repo / config.readme_path
    text = readme_path.read_text(encoding="utf-8")
    start = config.readme_marker_start
    end = config.readme_marker_end
    if start not in text or end not in text:
        raise RuntimeError(f"{config.readme_path} is missing capability snapshot markers")
    before, rest = text.split(start, maxsplit=1)
    _old, after = rest.split(end, maxsplit=1)
    replacement = f"{start}\n{snapshot.rstrip()}\n{end}"
    write_edited(readme_path, before + replacement + after, now)
    return readme_path


def bind_document_counts(text: str, counts: dict[str, int], *, source: str) -> str:
    """Return ``text`` with every count binding set to the manifest's value.

    Parameters
    ----------
    text : str
        A documentation page.
    counts : dict[str, int]
        The manifest's ``counts``.
    source : str
        The page's repository path, named when a binding is refused.

    Returns
    -------
    str
        The page with the present counts.

    Notes
    -----
    A called function raises ``RuntimeError`` if a binding names a count the manifest does not have.
    """

    def bound(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in counts:
            raise RuntimeError(f"{source} binds an unknown count: {key}")
        return f"<!-- count:{key} -->{counts[key]}<!-- /count -->"

    return DOC_COUNT_BINDING.sub(bound, text)


def stale_document_counts(repo: Path, manifest: dict[str, Any]) -> list[tuple[Path, str]]:
    """Return each public page whose bound counts differ from the manifest, rebound.

    Parameters
    ----------
    repo : Path
        Root of the repository.
    manifest : dict[str, Any]
        The manifest, whose ``documentation`` names the public pages.

    Returns
    -------
    list[tuple[Path, str]]
        The page and its text with current counts, for every page that changes.
    """
    stale: list[tuple[Path, str]] = []
    for relative in manifest["documentation"]["public_pages"]:
        page = repo / relative
        text = page.read_text(encoding="utf-8")
        rebound = bind_document_counts(text, manifest["counts"], source=relative)
        if rebound != text:
            stale.append((page, rebound))
    return stale


def write_outputs(
    manifest: dict[str, Any],
    *,
    json_output: Path,
    markdown_output: Path,
    now: datetime | None = None,
) -> tuple[Path, Path]:
    """Write deterministic JSON and Markdown outputs; the header year follows a change at ``now``."""
    json_output.parent.mkdir(parents=True, exist_ok=True)
    markdown_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_settled(markdown_output, render_markdown_snapshot(manifest), now)
    return json_output, markdown_output


def refresh_outputs(
    repo: Path,
    *,
    config: CapabilityManifestConfig,
    json_output: Path | None = None,
    markdown_output: Path | None = None,
    update_readme: bool = True,
    now: datetime | None = None,
) -> tuple[Path, Path, Path | None]:
    """Regenerate JSON, Markdown, and optionally the README snapshot and bound page counts.

    The README block repeats the Markdown file, its header year included. That year changes only
    when the inventory does; ``now`` is the moment of the change, the clock's without it.
    """
    manifest = build_capability_manifest(repo, config)
    json_path, markdown_path = write_outputs(
        manifest,
        json_output=repo / (json_output or config.json_output),
        markdown_output=repo / (markdown_output or config.markdown_output),
        now=now,
    )
    readme_path = None
    if update_readme:
        readme_path = refresh_readme_block(
            repo,
            markdown_path.read_text(encoding="utf-8"),
            config=config,
            now=now,
        )
        for page, rebound in stale_document_counts(repo, manifest):
            write_edited(page, rebound, now)
    return json_path, markdown_path, readme_path


def validate_manifest(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate a capability manifest payload."""
    errors: list[str] = []
    if payload.get("schema_version") != CAPABILITY_MANIFEST_SCHEMA_VERSION:
        errors.append("schema_version mismatch")
    for key in ("project", "counts", "package_exports", "models", "packaging"):
        if key not in payload:
            errors.append(f"missing top-level key: {key}")
    counts = payload.get("counts", {})
    if not isinstance(counts, dict):
        errors.append("counts must be an object")
    else:
        for key, value in counts.items():
            if not isinstance(value, int) or value < 0:
                errors.append(f"counts.{key} must be a non-negative integer")
    models = payload.get("models", {})
    if isinstance(models, dict) and isinstance(counts, dict):
        _check_count(
            errors,
            counts,
            "python_model_source_modules",
            models.get("python_source_modules"),
        )
        _check_count(errors, counts, "python_model_classes", models.get("python_classes"))
        _check_count(errors, counts, "studio_catalogue_models", models.get("catalogue"))
        _check_count(errors, counts, "model_documentation_pages", models.get("documentation_pages"))
        _check_count(errors, counts, "rust_pyo3_model_wrappers", models.get("rust_pyo3_wrappers"))
    return {"passed": not errors, "errors": errors}


def assert_outputs_current(
    repo: Path,
    *,
    config: CapabilityManifestConfig | None = None,
    json_output: Path | None = None,
    markdown_output: Path | None = None,
    check_readme: bool = True,
    now: datetime | None = None,
) -> None:
    """Raise if tracked generated outputs drift from current sources.

    A header that ends in an earlier year is no drift. ``now`` is the moment of the comparison,
    the clock's without it.
    """
    config = config or load_config(repo)
    manifest = build_capability_manifest(repo, config)
    expected_json = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    json_path = repo / (json_output or config.json_output)
    markdown_path = repo / (markdown_output or config.markdown_output)
    expected_markdown = settled_text(render_markdown_snapshot(manifest), markdown_path, now)
    errors: list[str] = []
    if not json_path.exists():
        errors.append(f"missing generated manifest: {json_path.relative_to(repo)}")
    elif json_path.read_text(encoding="utf-8") != expected_json:
        errors.append(f"stale generated manifest: {json_path.relative_to(repo)}")
    if not markdown_path.exists():
        errors.append(f"missing generated snapshot: {markdown_path.relative_to(repo)}")
    elif markdown_path.read_text(encoding="utf-8") != expected_markdown:
        errors.append(f"stale generated snapshot: {markdown_path.relative_to(repo)}")
    if check_readme:
        readme_path = repo / config.readme_path
        if not _readme_block_matches(readme_path, expected_markdown, config=config):
            errors.append(f"stale README capability block: {config.readme_path}")
        errors.extend(
            f"stale bound count: {page.relative_to(repo).as_posix()}"
            for page, _rebound in stale_document_counts(repo, manifest)
        )
    if errors:
        raise RuntimeError("; ".join(errors))


def _check_count(
    errors: list[str],
    counts: dict[str, Any],
    key: str,
    values: Any,
) -> None:
    if not isinstance(values, list):
        errors.append(f"models list missing for count {key}")
        return
    if counts.get(key) != len(values):
        errors.append(f"counts.{key} does not match list length")


def _load_pyproject(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _public_exports(init_path: Path) -> list[str]:
    if not init_path.exists():
        return []
    tree = ast.parse(init_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    return sorted(_literal_string_list(node.value))
    return []


def _literal_string_list(node: ast.AST) -> list[str]:
    if not isinstance(node, ast.List):
        return []
    values: list[str] = []
    for item in node.elts:
        if isinstance(item, ast.Constant) and isinstance(item.value, str):
            values.append(item.value)
    return values


def _python_model_sources(models_root: Path, *, repo: Path) -> list[str]:
    if not models_root.exists():
        return []
    return [_rel(path, repo) for path in _scan(models_root, "*.py") if path.name != "__init__.py"]


def _python_model_classes(models_root: Path, *, repo: Path) -> list[dict[str, str]]:
    if not models_root.exists():
        return []
    rows: list[dict[str, str]] = []
    for path in _scan(models_root, "*.py"):
        if path.name == "__init__.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                rows.append({"name": node.name, "path": _rel(path, repo)})
    return sorted(rows, key=lambda row: (row["name"], row["path"]))


def _catalogue_models(registry: Path) -> list[str]:
    """Return the model names the registry maps, as the Studio catalogue lists them.

    The registry is the ``_CLASS_TO_MODULE`` dictionary literal in the model
    package's ``__init__.py``; every key is a catalogue model.
    """
    if not registry.exists():
        return []
    for node in ast.parse(registry.read_text(encoding="utf-8")).body:
        if (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "_CLASS_TO_MODULE"
                for target in node.targets
            )
            and isinstance(node.value, ast.Dict)
        ):
            return sorted(
                key.value
                for key in node.value.keys
                if isinstance(key, ast.Constant) and isinstance(key.value, str)
            )
    return []


def _rust_pyo3_wrapper_names(path: Path) -> list[str]:
    """Return model-wrapper names from the facade and modular bindings."""
    sources = _scan(path, "*.rs", recursive=True) if path.is_dir() else [path]
    if path.is_file():
        bindings = path.parent / "bindings"
        if bindings.is_dir():
            sources.extend(_scan(bindings, "*.rs", recursive=True))

    names: set[str] = set()
    for source in sources:
        text = source.read_text(encoding="utf-8")
        names.update(re.findall(r'(?m)^[ \t]*py_neuron_default!\(\s*"([^"]+)"', text))
        names.update(re.findall(r'(?m)^[ \t]*#\[pyclass\(\s*name\s*=\s*"([^"]+)"', text))
    names.difference_update(_RUST_PYO3_NON_MODEL_CLASSES)
    return sorted(names)


def _project_extras(pyproject: dict[str, Any]) -> list[str]:
    extras = pyproject.get("project", {}).get("optional-dependencies", {})
    if not isinstance(extras, dict):
        return []
    return sorted(str(name) for name in extras)


def _workflow_files(workflows_root: Path, *, repo: Path) -> list[str]:
    if not workflows_root.exists():
        return []
    return [
        _rel(path, repo)
        for path in sorted(_scan(workflows_root, "*.yml") + _scan(workflows_root, "*.yaml"))
    ]


def _python_files(root: Path, *, repo: Path) -> list[str]:
    if not root.exists():
        return []
    return [_rel(path, repo) for path in _scan(root, "*.py", recursive=True)]


def _markdown_docs(
    root: Path,
    *,
    repo: Path,
    exclude_parts: tuple[str, ...],
    display_root: Path | None = None,
) -> list[str]:
    if not root.exists():
        return []
    relative_root = display_root or repo
    return [
        _rel(path, relative_root)
        for path in _scan(root, "*.md", recursive=True)
        if not set(path.relative_to(root).parts).intersection(exclude_parts)
    ]


def _hook_environment() -> dict[str, str]:
    """Return the environment with the folders of an enclosing Git command made absolute.

    Git gives the hook of a linked worktree ``GIT_DIR`` and no ``GIT_WORK_TREE``, or a
    relative one: the tree is then the folder the hook started in. ``git -C`` changes that
    folder, and Git would take the folder it lists for the top of the tree.
    """
    environment = dict(os.environ)
    if "GIT_DIR" in environment:
        environment["GIT_DIR"] = os.path.abspath(environment["GIT_DIR"])
        environment["GIT_WORK_TREE"] = os.path.abspath(environment.get("GIT_WORK_TREE", "."))
    return environment


def _index_listing(root: Path) -> frozenset[str] | None:
    """Return the files below ``root`` that the Git index records, or None outside Git.

    The index is the commit candidate: tracked files and staged additions. During a
    commit, Git points ``GIT_INDEX_FILE`` at the index of exactly what is being
    committed, and the inherited environment keeps it.
    """
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--cached", "-z"],
            capture_output=True,
            check=False,
            env=_hook_environment(),
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return frozenset(os.fsdecode(part) for part in completed.stdout.split(b"\0") if part)


def _scan(root: Path, pattern: str, *, recursive: bool = False) -> list[Path]:
    """List the files below ``root`` that match ``pattern`` and belong to the commit candidate.

    Inside a Git checkout only indexed files count, so untracked work in the same
    tree, such as another contributor's uncommitted files, cannot change a count.
    Outside Git every matching file on disk counts.
    """
    found = sorted(root.rglob(pattern) if recursive else root.glob(pattern))
    indexed = _index_listing(root)
    if indexed is None:
        return found
    return [path for path in found if path.relative_to(root).as_posix() in indexed]


def _rel(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _readme_block_matches(
    readme_path: Path,
    expected_markdown: str,
    *,
    config: CapabilityManifestConfig,
) -> bool:
    if not readme_path.exists():
        return False
    text = readme_path.read_text(encoding="utf-8")
    start = config.readme_marker_start
    end = config.readme_marker_end
    if start not in text or end not in text:
        return False
    block = text.split(start, maxsplit=1)[1].split(end, maxsplit=1)[0].strip()
    return block == expected_markdown.strip()


def main(argv: Iterable[str] | None = None) -> int:
    """Generate or validate capability outputs from repository sources.

    Parameters
    ----------
    argv : Iterable[str] | None, default=None
        CLI arguments; the process arguments are used when omitted.

    Returns
    -------
    int
        Zero for successful generation or validation, one for refused drift.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown-output", type=Path)
    parser.add_argument(
        "--no-readme",
        action="store_true",
        help="leave the README snapshot and pages with bound counts untouched",
    )
    parser.add_argument("--validate", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    repo = args.repo.resolve()
    config = load_config(repo, args.config)
    if args.validate is not None:
        report = validate_manifest(json.loads(args.validate.read_text(encoding="utf-8")))
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["passed"] else 1
    if args.check:
        try:
            assert_outputs_current(
                repo,
                config=config,
                json_output=args.output,
                markdown_output=args.markdown_output,
                check_readme=not args.no_readme,
            )
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        return 0

    json_path, markdown_path, readme_path = refresh_outputs(
        repo,
        config=config,
        json_output=args.output,
        markdown_output=args.markdown_output,
        update_readme=not args.no_readme,
    )
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")
    if readme_path is not None:
        print(f"Refreshed {readme_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
