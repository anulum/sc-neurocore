# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SPDX header audit tool

"""Audit and repair direct SPDX headers for tracked source/config files."""

from __future__ import annotations

import argparse
import fnmatch
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Collection, Iterable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.docstring_policy_git import POLICY_PATH
from tools.docstring_policy_scope import parse_policy
from tools.header_year import dated_text, present_year


SPDX_MARKER = "SPDX-License-Identifier: AGPL-3.0-or-later"
ORCID_MARKER = "ORCID: 0009-0009-3560-0851"
HEADER_BODY = (
    SPDX_MARKER,
    "Commercial license available",
    "© Concepts 1996–2026 Miroslav Šotek. All rights reserved.",
    "© Code 2020–2026 Miroslav Šotek. All rights reserved.",
    ORCID_MARKER,
    "Contact: www.anulum.li | protoscience@anulum.li",
)
"""The six lines that are the same in every file. The seventh is the title of the file."""

PLACEHOLDER_TITLE_LINE = "SC-NeuroCore — Source/config provenance header"
"""What the seventh line said before every file had a title of its own."""

HEADER_WINDOW_LINES = 20
LEGACY_METADATA_PREFIXES = (
    "SPDX-License-Identifier:",
    "Commercial license available",
    "© Concepts ",
    "© Code ",
    "ORCID:",
    "Contact:",
    PLACEHOLDER_TITLE_LINE,
)

DIRECT_HEADER_PREFIX_BY_EXTENSION = {
    ".go": "//",
    ".jl": "#",
    ".js": "//",
    ".mojo": "#",
    ".py": "#",
    ".rs": "//",
    ".sh": "#",
    ".sv": "//",
    ".tcl": "#",
    ".toml": "#",
    ".ts": "//",
    ".tsx": "//",
    ".v": "//",
    ".vh": "//",
    ".yaml": "#",
    ".yml": "#",
}
"""Comment-safe source/config extensions that require direct headers."""

REUSE_METADATA_EXTENSIONS = {
    ".ipynb",
    ".json",
    ".lock",
    ".md",
    ".png",
    ".rst",
    ".svg",
    ".txt",
    ".xml",
}
"""Extensions covered by repository-level REUSE annotations or binary policy."""

GENERATED_OR_DATA_GLOBS = (
    ".tmp_audit_compile/**",
    "benchmarks/baselines/**",
    "benchmarks/results/**",
    "data/**",
    "docs/_generated/**",
    "examples/output/**",
    "hdl/reports/**",
    "results/**",
    "sc_shd_pynq/**",
    "site/**",
    "studio/frontend/package-lock.json",
    "weights/**",
)
"""Tracked generated/data surfaces intentionally not rewritten in-place."""

UPSTREAM_REUSE_GLOBS = ("bridge/vendor/rayon-core/**",)
"""Upstream files retaining their licence through REUSE.toml annotations."""

MODIFIED_UPSTREAM_PATHS = {
    "bridge/vendor/rayon-core/Cargo.toml",
    "bridge/vendor/rayon-core/src/registry.rs",
    "bridge/vendor/rayon-core/src/sleep/README.md",
}
"""Locally modified upstream files retain the repository's direct-header rules."""


SKIP_PARTS = {
    ".git",
    ".mypy_cache",
    ".pixi",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "target",
    "venv",
}


GENERATED_PLACEHOLDER_GLOB = "src/sc_neurocore/neurons/model_descriptors/*.toml"
"""Descriptors whose header comes from their generator."""

HELD_PLACEHOLDER_PATHS = frozenset(
    {
        "benchmarks/bench_model_benda_herz.py",
        "benchmarks/bench_sc_compte_wm_behavior_ensemble.py",
        "benchmarks/bench_sc_compte_wm_network_all_runtimes.py",
        "benchmarks/bench_sc_compte_wm_network_mojo.py",
        "benchmarks/bench_sc_compte_wm_ring16.py",
        "engine/rust-toolchain.toml",
        "hdl/formal/catalogue/sc_compte_wm_ring16_formal.v",
        "src/sc_neurocore/accel/go/cmd/bench_sc_compte_wm_network/main.go",
        "src/sc_neurocore/accel/go/cmd/run_sc_compte_wm_network/main.go",
        "src/sc_neurocore/accel/go/sc_stochastic_rate_adaptation/__init__.py",
        "src/sc_neurocore/accel/go/sc_stochastic_rate_adaptation/sc_stochastic_rate_adaptation.go",
        "src/sc_neurocore/accel/go/services/butera_respiratory_test.go",
        "src/sc_neurocore/accel/go/services/connor_stevens_test.go",
        "src/sc_neurocore/accel/go/services/nlif.go",
        "src/sc_neurocore/accel/go/services/nlif_test.go",
        "src/sc_neurocore/accel/go/services/wang_buzsaki_test.go",
        "src/sc_neurocore/accel/julia/neurons/booth_rinzel.jl",
        "src/sc_neurocore/accel/julia/neurons/nlif.jl",
        "src/sc_neurocore/accel/julia/sc_compte_wm_network/Project.toml",
        "src/sc_neurocore/accel/julia/sc_compte_wm_network/bench_sc_compte_wm_network.jl",
        "src/sc_neurocore/accel/julia/sc_compte_wm_network/run_sc_compte_wm_network.jl",
        "src/sc_neurocore/accel/julia/sc_compte_wm_network/test_sc_compte_wm_network.jl",
        "src/sc_neurocore/accel/mojo/kernels/nlif.mojo",
        "src/sc_neurocore/accel/mojo/sc_stochastic_rate_adaptation/sc_stochastic_rate_adaptation_abi.mojo",
        "src/sc_neurocore/accel/sc_stochastic_rate_adaptation.py",
        "src/sc_neurocore/neurons/model_schemas/adex.toml",
        "src/sc_neurocore/neurons/model_schemas/benda_herz.toml",
        "src/sc_neurocore/neurons/model_schemas/chialvo_map.toml",
        "src/sc_neurocore/neurons/model_schemas/connor_stevens.toml",
        "src/sc_neurocore/neurons/model_schemas/courage_nekorkin_map.toml",
        "src/sc_neurocore/neurons/model_schemas/ermentrout_kopell_map_neuron.toml",
        "src/sc_neurocore/neurons/model_schemas/escape_rate.toml",
        "src/sc_neurocore/neurons/model_schemas/fitzhugh_nagumo.toml",
        "src/sc_neurocore/neurons/model_schemas/fitzhugh_rinzel.toml",
        "src/sc_neurocore/neurons/model_schemas/hindmarsh_rose.toml",
        "src/sc_neurocore/neurons/model_schemas/hodgkin_huxley.toml",
        "src/sc_neurocore/neurons/model_schemas/izhikevich.toml",
        "src/sc_neurocore/neurons/model_schemas/izhikevich2007.toml",
        "src/sc_neurocore/neurons/model_schemas/lif.toml",
        "src/sc_neurocore/neurons/model_schemas/morris_lecar.toml",
        "src/sc_neurocore/neurons/model_schemas/pernarowski.toml",
        "src/sc_neurocore/neurons/model_schemas/poisson.toml",
        "src/sc_neurocore/neurons/model_schemas/quadratic_if.toml",
        "src/sc_neurocore/neurons/model_schemas/rulkov_map.toml",
        "src/sc_neurocore/neurons/model_schemas/sc_four_state_glif.toml",
        "src/sc_neurocore/neurons/model_schemas/sc_stochastic_rate_adaptation.toml",
        "src/sc_neurocore/neurons/model_schemas/terman_wang.toml",
        "src/sc_neurocore/neurons/model_schemas/theta.toml",
        "src/sc_neurocore/neurons/model_schemas/wang_buzsaki.toml",
        "src/sc_neurocore/neurons/model_schemas/wilson_hr.toml",
        "tests/test_sc_compte_wm_ring16_rtl.py",
    }
)
"""Files that keep the placeholder until they are renewed for another reason.

A measurement, a receipt or a saved experiment holds the digest of these files, so another title
alone would make it stale. A file leaves this list with the change that gives it a title.
"""


class CoverageKind(str, Enum):
    """SPDX coverage category for a tracked repository file."""

    DIRECT_HEADER = "direct_header"
    GENERATED_OR_DATA = "generated_or_data"
    REUSE_METADATA = "reuse_metadata"
    UNCHECKED = "unchecked"


@dataclass(frozen=True, slots=True)
class SpdxRecord:
    """SPDX coverage classification for one tracked file."""

    path: str
    kind: CoverageKind
    missing_direct_header: bool
    reason: str
    placeholder_title: bool = False


def tracked_files(root: Path) -> list[str]:
    """Return tracked files from ``git ls-files`` under ``root``."""
    completed = subprocess.run(
        ["git", "ls-files"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return [line for line in completed.stdout.splitlines() if line]


def _is_generated_or_data(path: str) -> bool:
    """Return true when ``path`` is generated evidence or data."""
    return any(fnmatch.fnmatch(path, pattern) for pattern in GENERATED_OR_DATA_GLOBS)


def _has_skipped_part(path: str) -> bool:
    """Return true when ``path`` lives below a local build/cache tree."""
    return any(part in SKIP_PARTS for part in Path(path).parts)


def _direct_header_prefix(path: str) -> str | None:
    """Return the comment prefix used for direct headers, if any."""
    return DIRECT_HEADER_PREFIX_BY_EXTENSION.get(Path(path).suffix.lower())


def direct_header_text(path: str, title: str, now: datetime | None = None) -> str:
    """Return the seven-line direct header that a file gets.

    Parameters
    ----------
    path : str
        The file, whose extension decides how a comment begins.
    title : str
        What the file is, in a few words. It becomes the seventh line.
    now : datetime | None, default=None
        The moment of the change, with its time zone. The clock is read without it.

    Returns
    -------
    str
        The header without a line break at its end.

    Raises
    ------
    ValueError
        If files of this kind have no direct header, or if ``title`` is empty, is longer than one
        line or is the old placeholder.
    """
    prefix = _direct_header_prefix(path)
    if prefix is None:
        raise ValueError(f"no direct-header style for {path}")
    title_line = f"SC-NeuroCore — {title}"
    if title.split() != title.split(" ") or not title or title_line == PLACEHOLDER_TITLE_LINE:
        raise ValueError(f"{path} needs a title that says what the file is, in one line")
    header = "\n".join(f"{prefix} {line}" for line in (*HEADER_BODY, title_line))
    return dated_text(header, present_year(now))


def _leading_text(root: Path, path: str) -> str:
    """Return the lines in which the header of ``path`` has to stand, or nothing without the file."""
    try:
        lines = (root / path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[:HEADER_WINDOW_LINES])


def has_direct_header(root: Path, path: str) -> bool:
    """Return true when ``path`` carries the direct SPDX header near the top."""
    return _names_licence_and_author(_leading_text(root, path))


def _names_licence_and_author(text: str) -> bool:
    """Return true when the leading ``text`` of a file holds the direct SPDX header."""
    return SPDX_MARKER in text and ORCID_MARKER in text


def documented_python(root: Path) -> frozenset[str] | None:
    """Return the Python files that the documentation policy under ``root`` lists.

    A changed Python file has to join them, with its public names described. One that has not
    joined yet gets its title in the same change, so it may keep the placeholder until then.

    Parameters
    ----------
    root : Path
        The repository.

    Returns
    -------
    frozenset[str] | None
        The files, or None without a policy, where no file is excused.
    """
    policy = root / POLICY_PATH
    return frozenset(parse_policy(policy.read_bytes()).files) if policy.is_file() else None


def _has_unheld_placeholder(path: str, text: str, documented: Collection[str] | None) -> bool:
    """Return true when ``text`` carries the old placeholder and nothing keeps ``path`` from a title."""
    held = (
        path in HELD_PLACEHOLDER_PATHS
        or fnmatch.fnmatch(path, GENERATED_PLACEHOLDER_GLOB)
        or (documented is not None and path.endswith(".py") and path not in documented)
    )
    return not held and any(
        line.endswith(f" {PLACEHOLDER_TITLE_LINE}") for line in text.splitlines()
    )


def classify_path(root: Path, path: str, documented: Collection[str] | None = None) -> SpdxRecord:
    """Classify SPDX coverage for one tracked path.

    Parameters
    ----------
    root : Path
        The repository.
    path : str
        The file, relative to ``root``.
    documented : Collection[str] | None, default=None
        What ``documented_python`` returns. None excuses no Python file from a title.

    Returns
    -------
    SpdxRecord
        What the file's header has to be and what is wrong with it.
    """
    if _has_skipped_part(path):
        return SpdxRecord(path, CoverageKind.UNCHECKED, False, "local cache/build path")
    if _is_generated_or_data(path):
        return SpdxRecord(path, CoverageKind.GENERATED_OR_DATA, False, "generated/data artifact")
    if path not in MODIFIED_UPSTREAM_PATHS and any(
        fnmatch.fnmatch(path, pattern) for pattern in UPSTREAM_REUSE_GLOBS
    ):
        return SpdxRecord(path, CoverageKind.REUSE_METADATA, False, "upstream REUSE annotation")
    if _direct_header_prefix(path) is not None:
        text = _leading_text(root, path)
        return SpdxRecord(
            path,
            CoverageKind.DIRECT_HEADER,
            not _names_licence_and_author(text),
            "comment-safe source/config",
            placeholder_title=_has_unheld_placeholder(path, text, documented),
        )

    extension = Path(path).suffix.lower()
    if extension in REUSE_METADATA_EXTENSIONS or path == "REUSE.toml":
        return SpdxRecord(path, CoverageKind.REUSE_METADATA, False, "REUSE metadata annotation")
    return SpdxRecord(path, CoverageKind.UNCHECKED, False, "not a source/config policy target")


def collect_records(root: Path, paths: Iterable[str] | None = None) -> list[SpdxRecord]:
    """Collect SPDX coverage records for tracked or supplied files."""
    selected = tracked_files(root) if paths is None else list(paths)
    documented = documented_python(root)
    return [classify_path(root, path, documented) for path in selected]


def missing_direct_header_paths(root: Path, paths: Iterable[str] | None = None) -> list[str]:
    """Return direct-header policy targets missing the seven-line header."""
    return [
        record.path
        for record in collect_records(root, paths)
        if record.kind is CoverageKind.DIRECT_HEADER and record.missing_direct_header
    ]


def faulty_header_lines(records: Iterable[SpdxRecord]) -> list[str]:
    """Return one line for each file whose header is missing or has no title of its own."""
    return [
        record.path if record.missing_direct_header else f"{record.path}: name what the file is"
        for record in records
        if record.missing_direct_header or record.placeholder_title
    ]


def _insertion_index(lines: list[str]) -> int:
    """Return the line index where a direct header can be inserted."""
    index = 0
    if lines and lines[0].startswith("#!"):
        index = 1
    while index < len(lines) and lines[index].startswith("/// <reference "):
        index += 1
    return index


def _strip_comment_prefix(line: str, prefix: str) -> str | None:
    """Return comment body for ``line`` when it uses ``prefix``."""
    stripped = line.lstrip()
    if not stripped.startswith(prefix):
        return None
    return stripped[len(prefix) :].strip()


def _drop_legacy_metadata(lines: list[str], index: int, prefix: str) -> list[str]:
    """Remove old partial SPDX metadata at the insertion point."""
    rewritten = [*lines[:index]]
    cursor = index
    while cursor < len(lines):
        body = _strip_comment_prefix(lines[cursor], prefix)
        if body is None or not body.startswith(LEGACY_METADATA_PREFIXES):
            break
        cursor += 1
    if cursor > index and cursor < len(lines) and lines[cursor] == "":
        cursor += 1
    return [*rewritten, *lines[cursor:]]


def apply_direct_header(root: Path, path: str, title: str) -> bool:
    """Insert the direct header with ``title`` into ``path`` if it is missing."""
    if has_direct_header(root, path):
        return False

    prefix = _direct_header_prefix(path)
    if prefix is None:
        raise ValueError(f"no direct-header style for {path}")

    header = direct_header_text(path, title).splitlines()
    target = root / path
    original = target.read_text(encoding="utf-8")
    newline = "\n" if original.endswith("\n") else ""
    lines = original.splitlines()
    index = _insertion_index(lines)
    lines = _drop_legacy_metadata(lines, index, prefix)
    rewritten = "\n".join([*lines[:index], *header, "", *lines[index:]]) + newline
    target.write_text(rewritten, encoding="utf-8")
    return True


def _print_summary(records: Sequence[SpdxRecord]) -> None:
    """Print a stable SPDX coverage summary."""
    for kind in CoverageKind:
        count = sum(1 for record in records if record.kind is kind)
        print(f"{kind.value}: {count}")
    missing = sum(1 for record in records if record.missing_direct_header)
    print(f"missing_direct_headers: {missing}")
    print(f"placeholder_titles: {sum(1 for record in records if record.placeholder_title)}")


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="repository root")
    parser.add_argument(
        "--add",
        action="append",
        nargs=2,
        default=[],
        metavar=("PATH", "TITLE"),
        help="insert the missing direct header of PATH, whose last line says what the file is",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail if a direct header is missing or has no title of its own",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the SPDX header audit CLI."""
    args = _parser().parse_args(argv)
    root = args.root.resolve()

    for path, title in args.add:
        if apply_direct_header(root, path, title):
            print(f"repaired: {path}")

    records = collect_records(root)
    faults = faulty_header_lines(records)
    _print_summary(records)
    for line in faults:
        print(line)

    should_check = args.check or not args.add
    return 1 if should_check and faults else 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point.
    sys.exit(main())
