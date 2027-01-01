#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Model documentation evidence audit

"""Audit model documentation evidence without rewriting model pages.

The audit separates machine-checkable evidence from scientific review. It
resolves canonical model descriptors, source classes, re-export shims,
recursive test imports, benchmark artefacts, and non-primary documentation
pages (retained SC companions, re-export alias pages, secondary model pages,
and Rust-native engine model pages) so heuristic filename misses do not create
false gaps while genuine missing evidence remains fail-closed.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "sc-neurocore.model-doc-audit.v2"
DOC_REQUIRED_SECTIONS: tuple[str, ...] = (
    "equation",
    "parameter",
    "default",
    "benchmark",
    "verification",
)
RUBRIC_KEYS: tuple[str, ...] = (
    "has_doc_page",
    "has_equation_section",
    "has_parameter_section",
    "has_default_section",
    "has_benchmark_section",
    "has_verification_section",
    "has_source_link",
    "has_tests",
    "has_benchmark_artifact",
)
STATUS_ORDER: tuple[str, ...] = (
    "NEEDS_DOC_PAGE",
    "NEEDS_TEST",
    "NEEDS_BENCHMARK",
    "NEEDS_DOC_EVIDENCE",
    "PASS",
)
_RUST_SOURCE_RE = re.compile(r"engine/src/[A-Za-z0-9_./-]+\.rs")
_PYTHON_SOURCE_RE = re.compile(r"src/sc_neurocore/[A-Za-z0-9_./-]+\.py")


@dataclass(frozen=True)
class ModelSource:
    """Source evidence extracted from one primary neuron model module."""

    stem: str
    path: str
    classes: list[str]
    init_parameters: dict[str, list[str]]
    has_module_docstring: bool


@dataclass(frozen=True)
class ReexportModule:
    """Classless re-export or compatibility-alias module under ``neurons/models``."""

    stem: str
    path: str
    kind: str
    exported_names: list[str]
    targets: list[str]


@dataclass(frozen=True)
class ModelDescriptor:
    """Canonical TOML descriptor metadata and verified repository evidence paths."""

    path: str
    name: str
    class_name: str
    module: str
    doc_slug: str | None
    test_evidence: list[str]
    benchmark_paths: list[str]


@dataclass(frozen=True)
class DocEvidence:
    """Documentation evidence for one model source."""

    path: str | None
    has_equation_section: bool
    has_parameter_section: bool
    has_default_section: bool
    has_benchmark_section: bool
    has_verification_section: bool
    has_source_link: bool


@dataclass(frozen=True)
class ClassifiedDocPage:
    """Classification of a ``docs/api/models/*.md`` page outside primary entries."""

    path: str
    classification: str
    targets: list[str]


@dataclass(frozen=True)
class ModelAuditEntry:
    """One row in the model documentation audit manifest."""

    model: str
    source: ModelSource
    doc: DocEvidence
    tests: list[str]
    benchmark_artifacts: list[str]
    missing: list[str]
    status: str
    descriptors: list[str]
    companion_doc_pages: list[str]


def default_timestamp() -> str:
    """Return the current UTC timestamp formatted for audit manifests and filenames.

    Returns
    -------
    str
        UTC timestamp in ``YYYY-MM-DDTHHMMSSZ`` format.
    """
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%SZ")


def discover_sources(source_dir: Path) -> list[ModelSource]:
    """Return primary neuron model source modules that define at least one class.

    Parameters
    ----------
    source_dir : Path
        Directory containing neuron model Python modules.

    Returns
    -------
    list[ModelSource]
        Primary model modules in deterministic filename order.
    """
    sources, _ = _partition_model_modules(source_dir)
    return sources


def discover_reexports(source_dir: Path) -> list[ReexportModule]:
    """Return classless re-export and compatibility-alias modules under ``source_dir``.

    Parameters
    ----------
    source_dir : Path
        Directory containing neuron model Python modules.

    Returns
    -------
    list[ReexportModule]
        Classified classless modules in deterministic filename order.
    """
    _, reexports = _partition_model_modules(source_dir)
    return reexports


def load_model_descriptors(repo: Path) -> list[ModelDescriptor]:
    """Load canonical model descriptors and resolve existing evidence paths.

    Parameters
    ----------
    repo : Path
        Repository root directory.

    Returns
    -------
    list[ModelDescriptor]
        Parsed descriptors in deterministic filename order. ``test_evidence``
        holds only references to real ``tests/**/test_*.py`` files whose node
        selector, when given, names a test defined in the file;
        ``benchmark_paths`` holds repository files verified to exist on disk.
    """
    descriptor_dir = repo / "src/sc_neurocore/neurons/model_descriptors"
    if not descriptor_dir.is_dir():
        return []
    descriptors: list[ModelDescriptor] = []
    for path in sorted(descriptor_dir.glob("*.toml")):
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        metadata = raw.get("metadata", {})
        documentation = raw.get("documentation", {})
        validation = raw.get("validation", {})
        reproducibility = raw.get("reproducibility", {})
        slug_value = documentation.get("slug")
        doc_slug = (
            slug_value.strip() if isinstance(slug_value, str) and slug_value.strip() else None
        )
        descriptors.append(
            ModelDescriptor(
                path=path.relative_to(repo).as_posix(),
                name=str(metadata.get("name", path.stem)),
                class_name=str(metadata.get("class_name", "")),
                module=str(metadata.get("module", "")),
                doc_slug=doc_slug,
                test_evidence=_parse_verified_test_refs(validation.get("evidence"), repo=repo),
                benchmark_paths=_parse_verified_repo_refs(
                    reproducibility.get("benchmark"), repo=repo
                ),
            )
        )
    return descriptors


def build_manifest(repo: Path, *, timestamp: str | None = None) -> dict[str, Any]:
    """Build a JSON-serialisable model documentation audit manifest.

    Parameters
    ----------
    repo : Path
        Repository root directory to audit.
    timestamp : str | None, default=None
        Explicit UTC timestamp string. When omitted, :func:`default_timestamp`
        produces the current UTC wall-clock timestamp.

    Returns
    -------
    dict[str, Any]
        Structured audit manifest covering primary model entries, classified
        re-export modules, non-primary documentation pages, and remaining
        unmapped orphan pages.

    Raises
    ------
    ValueError
        If an explicitly supplied ``timestamp`` is empty or whitespace-only.
    """
    effective_timestamp = _resolve_timestamp(timestamp)
    source_dir = repo / "src/sc_neurocore/neurons/models"
    docs_dir = repo / "docs/api/models"
    tests_dir = repo / "tests"
    benchmarks_dir = repo / "benchmarks/results"

    sources, reexports = _partition_model_modules(source_dir)
    descriptors = load_model_descriptors(repo)
    doc_paths = sorted(docs_dir.glob("*.md")) if docs_dir.is_dir() else []
    test_paths = sorted(tests_dir.rglob("test_*.py")) if tests_dir.is_dir() else []
    benchmark_paths = (
        sorted(
            path
            for path in benchmarks_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in {".json", ".md", ".log", ".txt"}
        )
        if benchmarks_dir.is_dir()
        else []
    )
    module_tests, symbol_tests = _index_test_imports(test_paths, repo)

    entries = [
        audit_model(
            source,
            doc_paths,
            test_paths,
            benchmark_paths,
            repo=repo,
            descriptors=descriptors,
            module_tests=module_tests,
            symbol_tests=symbol_tests,
        )
        for source in sources
    ]
    classified_pages, orphan_doc_pages = _classify_unmatched_doc_pages(
        entries=entries,
        reexports=reexports,
        descriptors=descriptors,
        doc_paths=doc_paths,
        repo=repo,
    )

    status_counts: dict[str, int] = {}
    for entry in entries:
        status_counts[entry.status] = status_counts.get(entry.status, 0) + 1

    classification_counts: dict[str, int] = {}
    for page in classified_pages:
        classification_counts[page.classification] = (
            classification_counts.get(page.classification, 0) + 1
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": effective_timestamp,
        "repo": str(repo),
        "counts": {
            "source_models": len(sources),
            "reexport_modules": len(reexports),
            "doc_pages": len(doc_paths),
            "classified_doc_pages": len(classified_pages),
            "classified_doc_page_kinds": dict(sorted(classification_counts.items())),
            "orphan_doc_pages": len(orphan_doc_pages),
            "status": dict(sorted(status_counts.items())),
        },
        "rubric_keys": list(RUBRIC_KEYS),
        "entries": [asdict(entry) for entry in entries],
        "reexport_modules": [asdict(item) for item in reexports],
        "classified_doc_pages": [asdict(page) for page in classified_pages],
        "orphan_doc_pages": orphan_doc_pages,
        "notes": [
            "Machine evidence only; biological fidelity and equation correctness remain human review gates.",
            "Classless re-export and compatibility-alias modules are reported under reexport_modules rather than inflating source_models.",
            "Non-primary model documentation pages (retained SC companions, re-export alias pages, secondary model pages, and Rust engine models) are classified separately from unmapped orphan_doc_pages.",
        ],
    }


def audit_model(
    source: ModelSource,
    doc_paths: Sequence[Path],
    test_paths: Sequence[Path],
    benchmark_paths: Sequence[Path],
    *,
    repo: Path,
    descriptors: Sequence[ModelDescriptor] = (),
    module_tests: Mapping[str, set[str]] | None = None,
    symbol_tests: Mapping[str, set[str]] | None = None,
) -> ModelAuditEntry:
    """Audit one primary source model against descriptors, docs, tests, and benchmarks.

    Parameters
    ----------
    source : ModelSource
        Primary source module metadata.
    doc_paths : Sequence[Path]
        Available model documentation Markdown paths.
    test_paths : Sequence[Path]
        Available test module paths.
    benchmark_paths : Sequence[Path]
        Available benchmark result file paths.
    repo : Path
        Repository root directory.
    descriptors : Sequence[ModelDescriptor], default=()
        Canonical TOML descriptors for descriptor-backed evidence resolution.
    module_tests : Mapping[str, set[str]] | None, default=None
        Pre-indexed mapping from model module stems to importing test paths.
    symbol_tests : Mapping[str, set[str]] | None, default=None
        Pre-indexed mapping from model class names to importing test paths.

    Returns
    -------
    ModelAuditEntry
        Complete machine-evidence audit record for ``source``.
    """
    matched_descriptors = _descriptors_for_source(source, descriptors)
    aliases = _aliases_for_source(source, matched_descriptors)
    doc_path, companion_doc_pages = _resolve_doc_pages(
        source=source,
        matched_descriptors=matched_descriptors,
        doc_paths=doc_paths,
        aliases=aliases,
        repo=repo,
    )
    tests = _resolve_tests(
        source=source,
        matched_descriptors=matched_descriptors,
        test_paths=test_paths,
        aliases=aliases,
        repo=repo,
        module_tests=module_tests,
        symbol_tests=symbol_tests,
    )
    benchmark_artifacts = _resolve_benchmarks(
        matched_descriptors=matched_descriptors,
        benchmark_paths=benchmark_paths,
        aliases=aliases,
        repo=repo,
    )
    doc = (
        _inspect_doc(doc_path, source, matched_descriptors, repo=repo)
        if doc_path is not None
        else _missing_doc()
    )

    missing = _missing_rubric_items(
        doc=doc,
        has_doc_page=doc_path is not None,
        has_tests=bool(tests),
        has_benchmark_artifact=bool(benchmark_artifacts),
    )
    status = _status_for_missing(missing)

    return ModelAuditEntry(
        model=source.stem,
        source=source,
        doc=doc,
        tests=tests,
        benchmark_artifacts=benchmark_artifacts,
        missing=missing,
        status=status,
        descriptors=[desc.path for desc in matched_descriptors],
        companion_doc_pages=companion_doc_pages,
    )


def render_markdown(manifest: dict[str, Any]) -> str:
    """Render an append-only human-readable audit report.

    Parameters
    ----------
    manifest : dict[str, Any]
        Audit manifest produced by :func:`build_manifest`.

    Returns
    -------
    str
        Markdown summary report containing scope counts, rubric, priority queue,
        re-export inventory, classified non-primary pages, and unmapped orphans.
    """
    counts = manifest["counts"]
    status_counts = counts["status"]
    reexports = manifest.get("reexport_modules", [])
    classified_pages = manifest.get("classified_doc_pages", [])
    lines = [
        f"# Model Documentation Audit - {manifest['generated_at']}",
        "",
        "This report is append-only audit evidence. It does not rewrite public model pages.",
        "",
        "## Scope",
        "",
        f"- Source model modules: {counts['source_models']}",
        f"- Re-export / alias modules excluded from catalogue count: {counts.get('reexport_modules', len(reexports))}",
        f"- Model documentation pages: {counts['doc_pages']}",
        f"- Classified non-primary documentation pages: {counts.get('classified_doc_pages', len(classified_pages))}",
        f"- Unmapped orphan documentation pages: {counts['orphan_doc_pages']}",
        "",
        "## Status Counts",
        "",
        "| Status | Count |",
        "|---|---:|",
    ]
    for status, count in sorted(status_counts.items()):
        lines.append(f"| {status} | {count} |")

    entries = manifest["entries"]
    needs_review = [entry for entry in entries if entry["status"] != "PASS"]
    lines.extend(
        [
            "",
            "## Rubric",
            "",
            "| Key | Meaning |",
            "|---|---|",
            "| `has_doc_page` | A `docs/api/models/*.md` page maps to the source module via descriptor slug, module stem, or class alias. |",
            "| `has_equation_section` | The page contains equation/formulation language. |",
            "| `has_parameter_section` | The page contains parameter language. |",
            "| `has_default_section` | The page documents defaults or initial values. |",
            "| `has_benchmark_section` | The page contains benchmark/performance language. |",
            "| `has_verification_section` | The page contains verification/parity/test language. |",
            "| `has_source_link` | The page names the source path, module stem, class name, or descriptor slug. |",
            "| `has_tests` | At least one test file maps by descriptor evidence, AST import, or word-boundary alias. |",
            "| `has_benchmark_artifact` | At least one benchmark result artefact maps by descriptor or word-boundary alias. |",
            "",
            "## Priority Review Queue",
            "",
            "| Model | Status | Missing Evidence | Doc | Tests | Benchmarks |",
            "|---|---|---|---|---:|---:|",
        ]
    )
    for entry in needs_review[:75]:
        doc_path = entry["doc"]["path"] or "-"
        missing = ", ".join(entry["missing"]) or "-"
        lines.append(
            f"| `{entry['model']}` | {entry['status']} | {missing} | "
            f"`{doc_path}` | {len(entry['tests'])} | {len(entry['benchmark_artifacts'])} |"
        )

    if len(needs_review) > 75:
        lines.append(
            f"| ... | ... | {len(needs_review) - 75} more entries in JSON manifest | ... | ... | ... |"
        )

    if reexports:
        lines.extend(
            [
                "",
                "## Re-export and Compatibility Alias Modules",
                "",
                "| Module | Kind | Exported Symbols | Targets |",
                "|---|---|---|---|",
            ]
        )
        for item in reexports:
            symbols = ", ".join(item["exported_names"]) or "-"
            targets = ", ".join(item["targets"]) or "-"
            lines.append(f"| `{item['stem']}` | {item['kind']} | {symbols} | {targets} |")

    if classified_pages:
        lines.extend(
            [
                "",
                "## Classified Non-Primary Documentation Pages",
                "",
                "| Page | Classification | Backing Target(s) |",
                "|---|---|---|",
            ]
        )
        for page in classified_pages[:100]:
            targets = ", ".join(f"`{t}`" for t in page["targets"]) or "-"
            lines.append(f"| `{page['path']}` | {page['classification']} | {targets} |")
        if len(classified_pages) > 100:
            lines.append(f"| ... | ... | {len(classified_pages) - 100} more in JSON manifest |")

    lines.extend(
        [
            "",
            "## Orphan Documentation Pages",
            "",
            "These pages lack a verified Python source, descriptor, or Rust engine source link.",
            "",
        ]
    )
    orphan_doc_pages = manifest["orphan_doc_pages"]
    if orphan_doc_pages:
        lines.extend(f"- `{path}`" for path in orphan_doc_pages[:100])
        if len(orphan_doc_pages) > 100:
            lines.append(f"- ... {len(orphan_doc_pages) - 100} more in JSON manifest")
    else:
        lines.append("- None detected.")

    lines.extend(
        [
            "",
            "## Acceleration Plan",
            "",
            "1. Treat `PASS` entries as candidates for short human spot-check, not automatic scientific approval.",
            "2. Batch `NEEDS_TEST` and `NEEDS_BENCHMARK` through code/test work before prose upgrades.",
            "3. Batch `NEEDS_DOC_EVIDENCE` by model family and append dated evidence sections to affected pages.",
            "4. Require human review for equations, references, and biological interpretation before status promotion.",
            "",
        ]
    )
    return "\n".join(lines)


def render_review_batch(
    manifest: dict[str, Any],
    *,
    statuses: Sequence[str] = (),
    missing: Sequence[str] = (),
    limit: int = 25,
) -> str:
    """Render a focused append-only review queue from a full manifest.

    Parameters
    ----------
    manifest : dict[str, Any]
        Full audit manifest.
    statuses : Sequence[str], default=()
        Status filters (e.g. ``NEEDS_TEST``). Empty selects all non-``PASS`` rows.
    missing : Sequence[str], default=()
        Rubric keys that every returned entry must be missing.
    limit : int, default=25
        Maximum number of entries to include.

    Returns
    -------
    str
        Focused Markdown review batch document.
    """
    selected_statuses = _normalise_statuses(statuses)
    selected_missing = _normalise_missing_keys(missing)
    entries = _review_batch_entries(manifest, selected_statuses, selected_missing, limit=limit)
    status_label = ", ".join(selected_statuses) if selected_statuses else "non-PASS"
    missing_label = ", ".join(selected_missing) if selected_missing else "any"

    lines = [
        f"# Model Documentation Review Batch - {manifest['generated_at']}",
        "",
        f"Filter: `{status_label}`",
        f"Missing evidence: `{missing_label}`",
        f"Limit: `{limit}`",
        "",
        "This is a focused work queue derived from the full audit manifest. It does not rewrite model pages.",
        "",
        "| Model | Status | Missing Evidence | Doc | Suggested Next Action |",
        "|---|---|---|---|---|",
    ]
    for entry in entries:
        missing_str = ", ".join(entry["missing"]) or "-"
        doc_path = entry["doc"]["path"] or "-"
        lines.append(
            f"| `{entry['model']}` | {entry['status']} | {missing_str} | "
            f"`{doc_path}` | {_suggest_next_action(entry)} |"
        )

    if not entries:
        lines.append("| - | - | - | - | No matching entries. |")

    lines.extend(
        [
            "",
            "## Review Rules",
            "",
            "1. Add tests or benchmark artefacts before upgrading prose-only pages.",
            "2. Append dated evidence sections to existing model pages; do not replace current content.",
            "3. Keep biological interpretation and equation correctness as human-review gates.",
            "",
        ]
    )
    return "\n".join(lines)


def write_manifest_outputs(
    manifest: dict[str, Any], out_dir: Path, timestamp: str
) -> tuple[Path, Path]:
    """Write timestamped JSON and Markdown audit files.

    Parameters
    ----------
    manifest : dict[str, Any]
        Audit manifest to persist.
    out_dir : Path
        Target output directory (created if absent).
    timestamp : str
        Timestamp embedded in output filenames.

    Returns
    -------
    tuple[Path, Path]
        Paths to the written JSON and Markdown files.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_timestamp = _safe_filename_part(timestamp)
    json_path = out_dir / f"model_doc_audit_{safe_timestamp}.json"
    md_path = out_dir / f"model_doc_audit_{safe_timestamp}.md"
    json_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(manifest), encoding="utf-8")
    return json_path, md_path


def write_review_batch_output(
    manifest: dict[str, Any],
    out_dir: Path,
    timestamp: str,
    *,
    statuses: Sequence[str] = (),
    missing: Sequence[str] = (),
    limit: int = 25,
) -> Path:
    """Write a timestamped focused review batch Markdown file.

    Parameters
    ----------
    manifest : dict[str, Any]
        Full audit manifest.
    out_dir : Path
        Target output directory (created if absent).
    timestamp : str
        Timestamp embedded in the output filename.
    statuses : Sequence[str], default=()
        Status filters.
    missing : Sequence[str], default=()
        Missing rubric-key filters.
    limit : int, default=25
        Maximum entries in the batch.

    Returns
    -------
    Path
        Path to the written Markdown batch file.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_timestamp = _safe_filename_part(timestamp)
    status_slug = "_".join(_normalise_statuses(statuses)).lower() if statuses else "non_pass"
    missing_slug = "_".join(_normalise_missing_keys(missing)).lower() if missing else "any_missing"
    path = out_dir / f"model_doc_batch_{safe_timestamp}_{status_slug}_{missing_slug}.md"
    path.write_text(
        render_review_batch(
            manifest,
            statuses=statuses,
            missing=missing,
            limit=limit,
        ),
        encoding="utf-8",
    )
    return path


def _resolve_timestamp(timestamp: str | None) -> str:
    if timestamp is None:
        return default_timestamp()
    cleaned = timestamp.strip()
    if not cleaned:
        raise ValueError("timestamp must be a non-empty string")
    return cleaned


def _safe_filename_part(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", value).strip("_")


def _partition_model_modules(source_dir: Path) -> tuple[list[ModelSource], list[ReexportModule]]:
    if not source_dir.is_dir():
        return [], []
    sources: list[ModelSource] = []
    reexports: list[ReexportModule] = []
    for path in sorted(source_dir.glob("*.py")):
        if path.name == "__init__.py":
            continue
        source_or_reexport = _inspect_source_or_reexport(path)
        if isinstance(source_or_reexport, ModelSource):
            sources.append(source_or_reexport)
        else:
            reexports.append(source_or_reexport)
    return sources, reexports


def _inspect_source_or_reexport(path: Path) -> ModelSource | ReexportModule:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    classes: list[str] = []
    init_parameters: dict[str, list[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            classes.append(node.name)
            init_parameters[node.name] = _init_parameters(node)

    module_doc = ast.get_docstring(tree)
    if classes:
        return ModelSource(
            stem=path.stem,
            path=str(path),
            classes=classes,
            init_parameters=init_parameters,
            has_module_docstring=module_doc is not None,
        )

    exported_names: list[str] = []
    targets: list[str] = []
    has_symbol_alias = False
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module not in targets:
                targets.append(node.module)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    if isinstance(node.value, (ast.List, ast.Tuple)):
                        for elt in node.value.elts:
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                exported_names.append(elt.value)
                elif isinstance(target, ast.Name) and isinstance(node.value, ast.Name):
                    has_symbol_alias = True

    doc_lower = (module_doc or "").lower()
    kind = (
        "deprecated_alias"
        if has_symbol_alias or "deprecated" in doc_lower or "compatibility alias" in doc_lower
        else "reexport"
    )
    return ReexportModule(
        stem=path.stem,
        path=str(path),
        kind=kind,
        exported_names=exported_names,
        targets=targets,
    )


def _init_parameters(node: ast.ClassDef) -> list[str]:
    for body_node in node.body:
        if isinstance(body_node, ast.FunctionDef) and body_node.name == "__init__":
            return [arg.arg for arg in body_node.args.args if arg.arg != "self"]
    return []


def _bound_names(node: ast.AST) -> set[str]:
    """Return the names that executing ``node`` binds in its enclosing scope.

    Assignment, augmented and annotated targets, ``del``, loop and ``with`` targets, imports,
    ``except ... as``, match captures, walrus targets and nested definitions all count. A nested
    function, class or lambda body is its own scope, so only the definition's name, decorators,
    defaults and class arguments are read. ``from module import *`` is recorded as ``"*"``,
    because it may bind any name.
    """
    names: set[str] = set()
    pending: list[ast.AST] = [node]
    while pending:
        current = pending.pop()
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            if not isinstance(current, ast.Lambda):
                names.add(current.name)
                pending.extend(current.decorator_list)
            if isinstance(current, ast.ClassDef):
                pending.extend(current.bases)
                pending.extend(keyword.value for keyword in current.keywords)
            else:
                pending.extend(current.args.defaults)
                pending.extend(value for value in current.args.kw_defaults if value is not None)
            continue
        if isinstance(current, ast.Name) and isinstance(current.ctx, (ast.Store, ast.Del)):
            names.add(current.id)
        elif isinstance(current, (ast.Import, ast.ImportFrom)):
            names.update((alias.asname or alias.name).split(".")[0] for alias in current.names)
        elif isinstance(current, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and current.name:
            names.add(current.name)
        elif isinstance(current, ast.MatchMapping) and current.rest:
            names.add(current.rest)
        pending.extend(ast.iter_child_nodes(current))
    return names


def _final_definitions(
    scope: Sequence[ast.stmt],
) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef]:
    """Return, per name, the top-level definition that finally binds it in ``scope``.

    pytest collects what the namespace holds once the file has run, so a later definition
    replaces an earlier one. A name whose last binding is anything else (an assignment, an
    import, ``del``, a loop target, a definition inside a block), or that a ``global``
    declaration in ``scope`` names, has no entry: the file alone cannot settle its value. A star
    import opts the whole module out before this is asked (see :func:`_test_disabled`).
    """
    final: dict[str, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef] = {}
    for node in scope:
        for name in _bound_names(node):
            final.pop(name, None)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            final[node.name] = node
    for node in scope:
        for inner in ast.walk(node):
            if isinstance(inner, ast.Global):
                for name in inner.names:
                    final.pop(name, None)
    return final


def _attributes_rebound(scope: Sequence[ast.stmt], name: str) -> bool:
    """Return whether ``scope`` assigns or deletes an attribute of ``name``, other than ``__test__``.

    ``Name.attr = value`` or ``del Name.attr`` after a class definition can replace its
    constructor or remove a test method, and a chain rooted at the name (``Name.Inner.attr``) can
    do the same to a nested class; the audit refuses such a class instead of resolving the
    value. Only a direct ``Name.__test__`` is exempt, because :func:`_test_disabled` reads it; a
    chained ``Name.Inner.__test__`` counts like any other attribute write.
    """
    for node in scope:
        for target in ast.walk(node):
            if not (
                isinstance(target, ast.Attribute) and isinstance(target.ctx, (ast.Store, ast.Del))
            ):
                continue
            if target.attr == "__test__" and isinstance(target.value, ast.Name):
                continue
            root = target.value
            while isinstance(root, ast.Attribute):
                root = root.value
            if isinstance(root, ast.Name) and root.id == name:
                return True
    return False


def _test_disabled(body: Sequence[ast.stmt], name: str | None = None) -> bool:
    """Return whether ``body`` may leave ``__test__`` (or ``<name>.__test__``) false.

    Only a final ``__test__ = <true constant>`` keeps the tests. A false constant, a computed
    value, a binding inside a block, an import (a star import included) or ``del`` counts as an
    opt-out, because the file alone cannot show that the value is true.
    """
    disabled = False
    for node in body:
        if name is None:
            binds = not {"__test__", "*"}.isdisjoint(_bound_names(node))
        else:
            binds = any(
                isinstance(target, ast.Attribute)
                and target.attr == "__test__"
                and isinstance(target.value, ast.Name)
                and target.value.id == name
                and isinstance(target.ctx, (ast.Store, ast.Del))
                for target in ast.walk(node)
            )
        if binds:
            disabled = not (
                isinstance(node, (ast.Assign, ast.AnnAssign))
                and isinstance(node.value, ast.Constant)
                and bool(node.value.value)
            )
    return disabled


def _only_mark_decorators(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> bool:
    """Return whether every decorator of ``node`` is a ``pytest.mark.*`` marker, called or bare.

    Markers keep a test collectable. Any other decorator (a fixture under any name or alias, a
    wrapper, a class decorator) cannot be resolved statically, so the audit fails closed on it.
    """
    for decorator in node.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        while isinstance(target, ast.Attribute) and not (
            isinstance(target.value, ast.Attribute)
            and target.value.attr == "mark"
            and isinstance(target.value.value, ast.Name)
            and target.value.value.id == "pytest"
        ):
            target = target.value
        if not (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Attribute)
            and target.value.attr == "mark"
            and isinstance(target.value.value, ast.Name)
            and target.value.value.id == "pytest"
        ):
            return False
    return True


def _collectable(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef, scope: Sequence[ast.stmt]
) -> bool:
    """Return whether pytest's default rules collect ``node`` defined in ``scope``.

    The repository keeps pytest's defaults: a test function or method is named ``test*``; a test
    class is named ``Test*`` and binds neither ``__init__`` nor ``__new__`` in any form. Any
    ``__test__`` in the class body, or ``<name>.__test__`` beside the definition, other than a
    final true constant opts it out (see :func:`_test_disabled`). What the file alone cannot
    settle fails closed: a decorator other than a ``pytest.mark.*`` marker, a class with base
    classes or keywords, whose inherited constructor or opt-out is elsewhere, and a class whose
    attributes the scope assigns or deletes (see :func:`_attributes_rebound`).
    """
    if isinstance(node, ast.ClassDef):
        constructor = any(
            not {"__init__", "__new__"}.isdisjoint(_bound_names(member)) for member in node.body
        )
        return (
            node.name.startswith("Test")
            and not node.bases
            and not node.keywords
            and _only_mark_decorators(node)
            and not constructor
            and not _test_disabled(node.body)
            and not _test_disabled(scope, node.name)
            and not _attributes_rebound(scope, node.name)
        )
    return (
        node.name.startswith("test")
        and _only_mark_decorators(node)
        and not _test_disabled(scope, node.name)
    )


def _has_collectable_test(scope: Sequence[ast.stmt]) -> bool:
    """Return whether ``scope`` holds a test pytest collects, directly or in a collected class."""
    for node in _final_definitions(scope).values():
        if not _collectable(node, scope):
            continue
        if isinstance(node, ast.ClassDef):
            if _has_collectable_test(node.body):
                return True
        else:
            return True
    return False


def _selector_defined(tree: ast.Module, selector: str) -> bool:
    """Return whether ``selector`` names a test that pytest collects from this file.

    Each ``::`` part must name the definition that finally binds that name at its level (see
    :func:`_final_definitions`), and :func:`_collectable` must accept it; a function must end the
    selector, and a class that ends it must hold a collectable test. A parametrised id (``test_x[case]``) cannot be
    checked without running pytest, so it is not accepted: name the test function instead. A
    module-level ``__test__ = False`` leaves the file without tests.
    """
    if _test_disabled(tree.body):
        return False
    scope: Sequence[ast.stmt] = tree.body
    parts = selector.split("::")
    for index, part in enumerate(parts):
        name = part.strip()
        found = _final_definitions(scope).get(name)
        if found is None or not _collectable(found, scope):
            return False
        if isinstance(found, ast.ClassDef):
            scope = found.body
            if index == len(parts) - 1 and not _has_collectable_test(scope):
                return False
        elif index != len(parts) - 1:
            return False
    return True


def _parse_verified_test_refs(raw_value: object, *, repo: Path) -> list[str]:
    """Return the descriptor test references that resolve to real pytest evidence.

    A reference counts only when its path is a ``tests/**/test_*.py`` file that exists and
    parses, and either its ``::`` node selector names a test pytest collects from the file or,
    without a selector, the file holds at least one such test. Documents, sources, missing
    files, helper-only files and invalid, unknown or opted-out selectors are not test
    evidence, so a model whose descriptor names only those stays ``NEEDS_TEST``.
    """
    if not isinstance(raw_value, str) or not raw_value.strip():
        return []
    resolved: list[str] = []
    for part in re.split(r"[;,\n]+", raw_value):
        token = part.strip()
        if not token:
            continue
        path_text, separator, selector = token.partition("::")
        parts = Path(path_text.strip()).parts
        if (
            len(parts) < 2
            or parts[0] != "tests"
            or ".." in parts
            or not (parts[-1].startswith("test_") and parts[-1].endswith(".py"))
        ):
            continue
        target = repo.joinpath(*parts)
        if not target.is_file():
            continue
        rel = target.relative_to(repo).as_posix()
        try:
            tree = ast.parse(target.read_text(encoding="utf-8", errors="replace"), filename=rel)
        except SyntaxError:
            continue
        if separator:
            if not _selector_defined(tree, selector):
                continue
        elif _test_disabled(tree.body) or not _has_collectable_test(tree.body):
            continue
        if rel not in resolved:
            resolved.append(rel)
    return resolved


def _parse_verified_repo_refs(raw_value: object, *, repo: Path) -> list[str]:
    if not isinstance(raw_value, str) or not raw_value.strip():
        return []
    resolved: list[str] = []
    for part in re.split(r"[;,\n]+", raw_value):
        token = part.strip()
        if not token:
            continue
        if token.startswith("/") or ".." in Path(token).parts:
            continue
        target = repo / token
        if target.is_file():
            rel = target.relative_to(repo).as_posix()
            if rel not in resolved:
                resolved.append(rel)
    return resolved


def _index_test_imports(
    test_paths: Sequence[Path], repo: Path
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    module_tests: dict[str, set[str]] = {}
    symbol_tests: dict[str, set[str]] = {}
    for test_path in test_paths:
        rel = test_path.relative_to(repo).as_posix()
        text = test_path.read_text(encoding="utf-8", errors="replace")
        if "sc_neurocore.neurons" not in text:
            continue
        try:
            tree = ast.parse(text, filename=rel)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("sc_neurocore.neurons")
            ):
                parts = node.module.split(".")
                if len(parts) >= 4 and parts[2] == "models":
                    module_tests.setdefault(parts[3], set()).add(rel)
                for alias in node.names:
                    if alias.name != "*":
                        symbol_tests.setdefault(alias.name, set()).add(rel)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("sc_neurocore.neurons.models."):
                        stem = alias.name.split(".")[3]
                        module_tests.setdefault(stem, set()).add(rel)
    return module_tests, symbol_tests


def _descriptors_for_source(
    source: ModelSource, descriptors: Sequence[ModelDescriptor]
) -> list[ModelDescriptor]:
    class_set = set(source.classes)
    return [
        desc
        for desc in descriptors
        if desc.module == source.stem or (desc.class_name and desc.class_name in class_set)
    ]


def _aliases_for_source(source: ModelSource, descriptors: Sequence[ModelDescriptor]) -> list[str]:
    raw_aliases: set[str] = {
        source.stem,
        source.stem.replace("_neuron", ""),
        source.stem.replace("_cell", ""),
    }
    for class_name in source.classes:
        snake = _to_snake_case(class_name)
        raw_aliases.add(snake)
        raw_aliases.add(snake.replace("_neuron", ""))
        raw_aliases.add(snake.replace("_cell", ""))
    for desc in descriptors:
        for candidate in (desc.class_name, desc.name):
            if candidate:
                snake = _to_snake_case(candidate)
                raw_aliases.add(snake)
                raw_aliases.add(snake.replace("_neuron", ""))
                raw_aliases.add(snake.replace("_cell", ""))
    filtered = [alias for alias in raw_aliases if alias]
    # Longest and most specific aliases first so e.g. astrocyte_adapter beats astrocyte.
    return sorted(filtered, key=lambda item: (-len(item), item))


def _to_snake_case(value: str) -> str:
    value = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", value)
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", value)
    return value.lower()


def _resolve_doc_pages(
    *,
    source: ModelSource,
    matched_descriptors: Sequence[ModelDescriptor],
    doc_paths: Sequence[Path],
    aliases: Sequence[str],
    repo: Path,
) -> tuple[Path | None, list[str]]:
    by_stem = {path.stem: path for path in doc_paths}
    descriptor_docs: list[Path] = []
    for desc in matched_descriptors:
        if desc.doc_slug is None:
            continue
        candidate = repo / "docs/api" / f"{desc.doc_slug}.md"
        if candidate.is_file() and candidate not in descriptor_docs:
            descriptor_docs.append(candidate)

    primary: Path | None = None
    for candidate in descriptor_docs:
        if candidate.stem == source.stem:
            primary = candidate
            break
    if primary is None and source.stem in by_stem:
        primary = by_stem[source.stem]
    if primary is None and descriptor_docs:
        non_sc = [p for p in descriptor_docs if not p.stem.startswith("sc_")]
        primary = non_sc[0] if non_sc else descriptor_docs[0]
    if primary is None:
        for alias in aliases:
            if alias in by_stem:
                primary = by_stem[alias]
                break

    companions = sorted(
        path.relative_to(repo).as_posix() for path in descriptor_docs if path != primary
    )
    return primary, companions


def _resolve_tests(
    *,
    source: ModelSource,
    matched_descriptors: Sequence[ModelDescriptor],
    test_paths: Sequence[Path],
    aliases: Sequence[str],
    repo: Path,
    module_tests: Mapping[str, set[str]] | None,
    symbol_tests: Mapping[str, set[str]] | None,
) -> list[str]:
    hits: set[str] = set()
    for desc in matched_descriptors:
        hits.update(desc.test_evidence)
    if module_tests is not None:
        hits.update(module_tests.get(source.stem, set()))
    if symbol_tests is not None:
        for class_name in source.classes:
            hits.update(symbol_tests.get(class_name, set()))
    hits.update(_matching_paths(test_paths, aliases, repo))
    return sorted(hits)


def _resolve_benchmarks(
    *,
    matched_descriptors: Sequence[ModelDescriptor],
    benchmark_paths: Sequence[Path],
    aliases: Sequence[str],
    repo: Path,
) -> list[str]:
    hits: set[str] = set()
    for desc in matched_descriptors:
        hits.update(desc.benchmark_paths)
    hits.update(_matching_paths(benchmark_paths, aliases, repo))
    return sorted(hits)


def _matching_paths(paths: Sequence[Path], aliases: Sequence[str], repo: Path) -> list[str]:
    matches: list[str] = []
    for path in paths:
        rel_posix = path.relative_to(repo).as_posix()
        haystack = f"{path.stem} {rel_posix}".lower()
        if any(_alias_hits_text(alias, haystack) for alias in aliases):
            matches.append(rel_posix)
    return matches


def _alias_hits_text(alias: str, text: str) -> bool:
    normalised = alias.lower()
    if not normalised:
        return False
    for variant in (normalised, normalised.replace("_", "-")):
        pattern = rf"(?<![a-z0-9]){re.escape(variant)}(?![a-z0-9])"
        if re.search(pattern, text) is not None:
            return True
    return False


def _inspect_doc(
    path: Path,
    source: ModelSource,
    matched_descriptors: Sequence[ModelDescriptor],
    *,
    repo: Path,
) -> DocEvidence:
    text = path.read_text(encoding="utf-8", errors="replace").lower()
    rel_path = path.relative_to(repo).as_posix()
    source_path = Path(source.path)
    source_rel = (
        source_path.relative_to(repo).as_posix() if source_path.is_absolute() else source.path
    )
    source_needles = [source_rel.lower(), source.stem.lower()]
    source_needles.extend(cls.lower() for cls in source.classes)
    source_needles.extend(
        desc.doc_slug.lower() for desc in matched_descriptors if desc.doc_slug is not None
    )
    return DocEvidence(
        path=rel_path,
        has_equation_section=_contains_any(
            text, ("equation", "formulation", "dynamics", "update rule")
        ),
        has_parameter_section=_contains_any(text, ("parameter", "parameters")),
        has_default_section=_contains_any(text, ("default", "initial")),
        has_benchmark_section=_contains_any(
            text, ("benchmark", "performance", "throughput", "latency")
        ),
        has_verification_section=_contains_any(
            text, ("verification", "parity", "test", "validated")
        ),
        has_source_link=_contains_any(text, source_needles),
    )


def _contains_any(text: str, needles: Iterable[str]) -> bool:
    return any(needle in text for needle in needles)


def _missing_doc() -> DocEvidence:
    return DocEvidence(
        path=None,
        has_equation_section=False,
        has_parameter_section=False,
        has_default_section=False,
        has_benchmark_section=False,
        has_verification_section=False,
        has_source_link=False,
    )


def _missing_rubric_items(
    *,
    doc: DocEvidence,
    has_doc_page: bool,
    has_tests: bool,
    has_benchmark_artifact: bool,
) -> list[str]:
    checks = {
        "has_doc_page": has_doc_page,
        "has_equation_section": doc.has_equation_section,
        "has_parameter_section": doc.has_parameter_section,
        "has_default_section": doc.has_default_section,
        "has_benchmark_section": doc.has_benchmark_section,
        "has_verification_section": doc.has_verification_section,
        "has_source_link": doc.has_source_link,
        "has_tests": has_tests,
        "has_benchmark_artifact": has_benchmark_artifact,
    }
    return [key for key in RUBRIC_KEYS if not checks[key]]


def _status_for_missing(missing: Sequence[str]) -> str:
    if not missing:
        return "PASS"
    if "has_doc_page" in missing:
        return "NEEDS_DOC_PAGE"
    if "has_tests" in missing:
        return "NEEDS_TEST"
    if "has_benchmark_artifact" in missing:
        return "NEEDS_BENCHMARK"
    return "NEEDS_DOC_EVIDENCE"


def _normalise_statuses(statuses: Sequence[str]) -> tuple[str, ...]:
    normalised = tuple(dict.fromkeys(status.upper() for status in statuses))
    unknown = [status for status in normalised if status not in STATUS_ORDER]
    if unknown:
        expected = ", ".join(STATUS_ORDER)
        raise argparse.ArgumentTypeError(
            f"unknown audit status {unknown[0]!r}; expected one of: {expected}"
        )
    return normalised


def _normalise_missing_keys(missing: Sequence[str]) -> tuple[str, ...]:
    normalised = tuple(dict.fromkeys(key.lower() for key in missing))
    unknown = [key for key in normalised if key not in RUBRIC_KEYS]
    if unknown:
        expected = ", ".join(RUBRIC_KEYS)
        raise argparse.ArgumentTypeError(
            f"unknown missing-evidence key {unknown[0]!r}; expected one of: {expected}"
        )
    return normalised


def _review_batch_entries(
    manifest: dict[str, Any],
    statuses: Sequence[str],
    missing: Sequence[str],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    if limit < 1:
        raise argparse.ArgumentTypeError("--batch-limit must be at least 1")
    selected = set(statuses)
    selected_missing = set(missing)
    entries = [
        entry
        for entry in manifest["entries"]
        if (entry["status"] in selected if selected else entry["status"] != "PASS")
        and (selected_missing.issubset(set(entry["missing"])) if selected_missing else True)
    ]
    status_rank = {status: index for index, status in enumerate(STATUS_ORDER)}
    entries.sort(key=lambda entry: (status_rank.get(entry["status"], 999), entry["model"]))
    return entries[:limit]


def _suggest_next_action(entry: dict[str, Any]) -> str:
    missing = set(entry["missing"])
    if "has_doc_page" in missing:
        return "Create a model page from source, then add evidence sections."
    if "has_tests" in missing:
        return "Add or map behavioural/parity tests before prose promotion."
    if "has_benchmark_artifact" in missing:
        return "Add benchmark evidence or attach existing artefact mapping."
    return "Append dated equation, parameter, benchmark, or verification evidence."


def _classify_unmatched_doc_pages(
    *,
    entries: Sequence[ModelAuditEntry],
    reexports: Sequence[ReexportModule],
    descriptors: Sequence[ModelDescriptor],
    doc_paths: Sequence[Path],
    repo: Path,
) -> tuple[list[ClassifiedDocPage], list[str]]:
    primary_docs = {entry.doc.path for entry in entries if entry.doc.path is not None}
    companion_targets: dict[str, list[str]] = {}
    for entry in entries:
        src_path = Path(entry.source.path)
        src_rel = (
            src_path.relative_to(repo).as_posix() if src_path.is_absolute() else entry.source.path
        )
        for companion in entry.companion_doc_pages:
            companion_targets.setdefault(companion, []).append(src_rel)

    descriptor_by_doc: dict[str, list[ModelDescriptor]] = {}
    for desc in descriptors:
        if desc.doc_slug is not None:
            doc_rel = f"docs/api/{desc.doc_slug}.md"
            descriptor_by_doc.setdefault(doc_rel, []).append(desc)

    reexport_aliases: dict[str, str] = {}
    for item in reexports:
        reexport_rel = (
            Path(item.path).relative_to(repo).as_posix()
            if Path(item.path).is_absolute()
            else item.path
        )
        for alias in {
            item.stem,
            item.stem.replace("_neuron", ""),
            item.stem.replace("_cell", ""),
        }:
            if alias:
                reexport_aliases[alias] = reexport_rel

    classified: list[ClassifiedDocPage] = []
    orphans: list[str] = []

    for path in doc_paths:
        rel = path.relative_to(repo).as_posix()
        if rel in primary_docs:
            continue

        if rel in companion_targets:
            classified.append(
                ClassifiedDocPage(
                    path=rel,
                    classification="retained_sc_companion",
                    targets=sorted(set(companion_targets[rel])),
                )
            )
            continue

        if path.stem in reexport_aliases:
            classified.append(
                ClassifiedDocPage(
                    path=rel,
                    classification="reexport_alias_page",
                    targets=[reexport_aliases[path.stem]],
                )
            )
            continue

        text = path.read_text(encoding="utf-8", errors="replace")
        py_refs = sorted({ref for ref in _PYTHON_SOURCE_RE.findall(text) if (repo / ref).is_file()})
        rs_refs = sorted({ref for ref in _RUST_SOURCE_RE.findall(text) if (repo / ref).is_file()})

        sc_py_refs = [ref for ref in py_refs if ref.startswith("src/sc_neurocore/neurons/sc_")]
        if sc_py_refs:
            classified.append(
                ClassifiedDocPage(
                    path=rel,
                    classification="retained_sc_companion",
                    targets=sc_py_refs,
                )
            )
            continue

        model_py_refs = [
            ref for ref in py_refs if ref.startswith("src/sc_neurocore/neurons/models/")
        ]
        if model_py_refs:
            classified.append(
                ClassifiedDocPage(
                    path=rel,
                    classification="secondary_model_page",
                    targets=model_py_refs,
                )
            )
            continue

        if rel in descriptor_by_doc:
            classified.append(
                ClassifiedDocPage(
                    path=rel,
                    classification="retained_sc_companion",
                    targets=sorted(desc.path for desc in descriptor_by_doc[rel]),
                )
            )
            continue

        if rs_refs:
            classified.append(
                ClassifiedDocPage(
                    path=rel,
                    classification="rust_engine_model",
                    targets=rs_refs,
                )
            )
            continue

        orphans.append(rel)

    return classified, orphans


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Repository root")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("docs/internal"),
        help="Directory for timestamped JSON and Markdown outputs",
    )
    parser.add_argument(
        "--timestamp",
        default=None,
        help="Audit timestamp embedded in output filenames and manifests (defaults to current UTC time)",
    )
    parser.add_argument("--json", action="store_true", help="Print manifest JSON to stdout")
    parser.add_argument(
        "--batch-status",
        action="append",
        default=[],
        metavar="STATUS",
        help="Also write a focused review batch for STATUS. Repeat for multiple statuses.",
    )
    parser.add_argument(
        "--batch-missing",
        action="append",
        default=[],
        metavar="RUBRIC_KEY",
        help="Restrict the review batch to entries missing RUBRIC_KEY. Repeat to require multiple keys.",
    )
    parser.add_argument(
        "--batch-limit",
        type=int,
        default=25,
        help="Maximum number of entries in the focused review batch",
    )
    parser.add_argument(
        "--check", action="store_true", help="Return non-zero if any entry is not PASS"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the model documentation audit CLI.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command-line arguments. ``None`` reads ``sys.argv[1:]``.

    Returns
    -------
    int
        Exit status: ``0`` on success, or ``1`` when ``--check`` is active and
        any primary model entry is not ``PASS``.
    """
    args = _parse_args(argv)
    repo = args.repo.resolve()
    out_dir = args.out_dir if args.out_dir.is_absolute() else repo / args.out_dir
    timestamp = _resolve_timestamp(args.timestamp)
    manifest = build_manifest(repo, timestamp=timestamp)
    json_path, md_path = write_manifest_outputs(manifest, out_dir, timestamp)
    batch_path = (
        write_review_batch_output(
            manifest,
            out_dir,
            timestamp,
            statuses=args.batch_status,
            missing=args.batch_missing,
            limit=args.batch_limit,
        )
        if args.batch_status or args.batch_missing
        else None
    )

    if args.json:
        print(json.dumps(manifest, indent=2, sort_keys=True))
    else:
        print(f"Wrote {json_path}")
        print(f"Wrote {md_path}")
        if batch_path is not None:
            print(f"Wrote {batch_path}")
        print(json.dumps(manifest["counts"], indent=2, sort_keys=True))

    if args.check and manifest["counts"]["status"] != {"PASS": manifest["counts"]["source_models"]}:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
