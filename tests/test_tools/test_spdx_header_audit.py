# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SPDX header audit tests

"""Tests for the source/config SPDX header audit tool."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from tools import spdx_header_audit
from tools.host_limits import time_limit

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


def _write(root: Path, relative: str, text: str) -> None:
    """Write a test file below ``root``."""
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def test_classifies_comment_safe_source_as_direct_header(tmp_path: Path) -> None:
    """Comment-safe source files require a direct seven-line header."""
    path = "studio/frontend/src/App.tsx"
    _write(tmp_path, path, "export default function App() { return null; }\n")

    record = spdx_header_audit.classify_path(tmp_path, path)

    assert record.kind is spdx_header_audit.CoverageKind.DIRECT_HEADER
    assert record.missing_direct_header


def test_classifies_json_and_generated_artifacts_without_rewriting(tmp_path: Path) -> None:
    """JSON data and generated evidence are separated from direct headers."""
    schema_path = "src/sc_neurocore/neurons/model_schemas/lif.json"
    generated_path = "benchmarks/results/bench_lif.json"
    _write(tmp_path, schema_path, '{"type": "object"}\n')
    _write(tmp_path, generated_path, '{"elapsed": 1.0}\n')

    schema_record = spdx_header_audit.classify_path(tmp_path, schema_path)
    generated_record = spdx_header_audit.classify_path(tmp_path, generated_path)

    assert schema_record.kind is spdx_header_audit.CoverageKind.REUSE_METADATA
    assert generated_record.kind is spdx_header_audit.CoverageKind.GENERATED_OR_DATA
    assert not schema_record.missing_direct_header
    assert not generated_record.missing_direct_header


def test_apply_direct_header_preserves_shebang(tmp_path: Path) -> None:
    """Shell scripts keep the interpreter line before the SPDX header."""
    path = "scripts/run_lane.sh"
    _write(tmp_path, path, "#!/usr/bin/env bash\nset -euo pipefail\n")

    assert spdx_header_audit.apply_direct_header(tmp_path, path, "Lane runner")

    lines = (tmp_path / path).read_text(encoding="utf-8").splitlines()
    assert lines[7] == "# SC-NeuroCore — Lane runner"
    assert lines[0] == "#!/usr/bin/env bash"
    assert "SPDX-License-Identifier: AGPL-3.0-or-later" in lines[1]
    assert "ORCID: 0009-0009-3560-0851" in "\n".join(lines[:8])


def test_apply_direct_header_preserves_typescript_reference(tmp_path: Path) -> None:
    """TypeScript reference directives remain before the inserted header."""
    path = "studio/frontend/src/vite-env.d.ts"
    _write(tmp_path, path, '/// <reference types="vite/client" />\n')

    assert spdx_header_audit.apply_direct_header(tmp_path, path, "Types of the build tool")

    lines = (tmp_path / path).read_text(encoding="utf-8").splitlines()
    assert lines[0] == '/// <reference types="vite/client" />'
    assert "SPDX-License-Identifier: AGPL-3.0-or-later" in lines[1]


def test_missing_direct_header_paths_ignores_reuse_and_generated_files(tmp_path: Path) -> None:
    """The missing list contains only direct-header policy targets."""
    _write(tmp_path, "src/demo.go", "package demo\n")
    _write(tmp_path, "src/schema.json", "{}\n")
    _write(tmp_path, "sc_shd_pynq/generated.v", "module generated; endmodule\n")

    missing = spdx_header_audit.missing_direct_header_paths(
        tmp_path,
        paths=("src/demo.go", "src/schema.json", "sc_shd_pynq/generated.v"),
    )

    assert missing == ["src/demo.go"]


@pytest.mark.parametrize(
    "title", ["", " ", " Lane runner", "Lane\nrunner", "Source/config provenance header"]
)
def test_a_header_without_a_real_title_is_refused(tmp_path: Path, title: str) -> None:
    """Nothing is written for a title that does not say in one line what the file is."""
    _write(tmp_path, "scripts/lane.py", "LANE = 1\n")

    with pytest.raises(ValueError, match="scripts/lane.py needs a title"):
        spdx_header_audit.apply_direct_header(tmp_path, "scripts/lane.py", title)

    assert (tmp_path / "scripts/lane.py").read_text(encoding="utf-8") == "LANE = 1\n"


def test_the_command_names_a_placeholder_title_and_adds_a_real_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The check fails for a copied placeholder and for a missing header, and passes after repair."""
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True, timeout=time_limit(600))
    header = spdx_header_audit.direct_header_text("scripts/lane.py", "Lane")
    placeholder = header.replace("SC-NeuroCore — Lane", spdx_header_audit.PLACEHOLDER_TITLE_LINE)
    _write(tmp_path, "scripts/lane.py", f"{placeholder}\n\nLANE = 1\n")
    _write(tmp_path, "scripts/bare.py", "BARE = 1\n")
    subprocess.run(
        ["git", "-C", str(tmp_path), "add", "scripts"], check=True, timeout=time_limit(600)
    )
    root = ["--root", str(tmp_path)]

    assert spdx_header_audit.main([*root, "--check"]) == 1
    assert capsys.readouterr().out.splitlines()[-4:] == [
        "missing_direct_headers: 1",
        "placeholder_titles: 1",
        "scripts/bare.py",
        "scripts/lane.py: name what the file is",
    ]

    _write(tmp_path, "scripts/lane.py", f"{header}\n\nLANE = 1\n")
    assert spdx_header_audit.main([*root, "--add", "scripts/bare.py", "Bare", "--check"]) == 0
    assert capsys.readouterr().out.startswith("repaired: scripts/bare.py\n")
    assert spdx_header_audit.main([*root, "--add", "scripts/bare.py", "Bare"]) == 0
    assert "repaired" not in capsys.readouterr().out


def test_python_without_reviewed_documentation_keeps_the_placeholder(tmp_path: Path) -> None:
    """The file gets its title with its documentation; another kind of file gets no such delay."""
    title = f"# {spdx_header_audit.PLACEHOLDER_TITLE_LINE}\n"
    header = spdx_header_audit.direct_header_text("scripts/lane.py", "Lane")
    paths = ["scripts/reviewed.py", "scripts/later.py", "scripts/lane.sh"]
    for path in paths:
        _write(tmp_path, path, header.replace("# SC-NeuroCore — Lane", title))
    _write(
        tmp_path,
        "docs/docstring_policy.toml",
        "[quality]\nmin_docstring_chars = 20\nexpected_file_count = 1\n\n"
        '[[file]]\npath = "scripts/reviewed.py"\n',
    )

    records = spdx_header_audit.collect_records(tmp_path, paths)

    assert [record.placeholder_title for record in records] == [True, False, True]


def test_only_files_whose_digest_is_recorded_keep_the_placeholder() -> None:
    """A file with a title of its own leaves the list, so the list can only become shorter."""
    root = Path(__file__).resolve().parents[2]
    for path in spdx_header_audit.HELD_PLACEHOLDER_PATHS:
        text = (root / path).read_text(encoding="utf-8")
        assert spdx_header_audit.PLACEHOLDER_TITLE_LINE in text, path


def test_vendored_rayon_licence_scope_matches_committed_reuse_annotations() -> None:
    """Real upstream files use MIT/Apache metadata while local modifications require headers."""
    root = Path(__file__).resolve().parents[2]
    annotations = tomllib.loads((root / "REUSE.toml").read_text())["annotations"]
    upstream = next(
        item for item in annotations if item["path"] == list(spdx_header_audit.UPSTREAM_REUSE_GLOBS)
    )
    assert upstream["SPDX-License-Identifier"] == "MIT OR Apache-2.0"
    modified = next(
        item
        for item in annotations
        if set(item["path"]) == spdx_header_audit.MODIFIED_UPSTREAM_PATHS
    )
    assert modified["SPDX-License-Identifier"] == "AGPL-3.0-or-later AND (MIT OR Apache-2.0)"
    sources = list((root / "bridge/vendor/rayon-core").rglob("*.rs"))
    assert sources
    for source in sources:
        path = source.relative_to(root).as_posix()
        record = spdx_header_audit.classify_path(root, path)
        expected = (
            spdx_header_audit.CoverageKind.DIRECT_HEADER
            if path in spdx_header_audit.MODIFIED_UPSTREAM_PATHS
            else spdx_header_audit.CoverageKind.REUSE_METADATA
        )
        assert record.kind is expected, path
        assert not record.missing_direct_header, path
