# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — API documentation generator tests

"""Verify public source extraction, call signatures and API-reference freshness."""

import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from scripts.generate_docs import (
    build_markdown,
    check_markdown,
    generate_markdown,
    main,
    parse_file,
)
from tools.host_limits import time_limit


def test_generate_markdown_skips_embedded_tool_environments(tmp_path: Path) -> None:
    """Embedded tool environments under source trees must not enter API docs."""
    src_dir = tmp_path / "src" / "sc_neurocore"
    package_dir = src_dir / "core"
    package_dir.mkdir(parents=True)
    (package_dir / "stable.py").write_text(
        '"""Stable public module."""\n\n'
        "class StableApi:\n"
        '    """Documented public class."""\n'
        "    def run(self) -> None:\n"
        '        """Run the API."""\n',
        encoding="utf-8",
    )

    embedded = src_dir / "accel" / "mojo" / "venv" / "lib" / "python3.14"
    embedded.mkdir(parents=True)
    (embedded / "python314_only.py").write_text(
        "def broken(:\n    pass\n",
        encoding="utf-8",
    )

    output = tmp_path / "API_REFERENCE.md"

    generate_markdown(src_dir, output)

    rendered = output.read_text(encoding="utf-8")
    assert "Module `core.stable`" in rendered
    assert "StableApi" in rendered
    assert ".pixi" not in rendered
    assert "python314_only" not in rendered


def test_generate_markdown_fails_on_invalid_product_source(tmp_path: Path) -> None:
    """Invalid first-party source must fail generation instead of being hidden."""
    src_dir = tmp_path / "src" / "sc_neurocore"
    package_dir = src_dir / "core"
    package_dir.mkdir(parents=True)
    (package_dir / "broken.py").write_text(
        "def broken(:\n    pass\n",
        encoding="utf-8",
    )

    with pytest.raises(SyntaxError):
        generate_markdown(src_dir, tmp_path / "API_REFERENCE.md")


def test_generate_markdown_escapes_docstring_reference_syntax(
    tmp_path: Path,
) -> None:
    """Generated docstrings must not create unresolved MkDocs references."""
    src_dir = tmp_path / "src" / "sc_neurocore"
    package_dir = src_dir / "core"
    package_dir.mkdir(parents=True)
    (package_dir / "matrix.py").write_text(
        '"""Matrix helpers."""\n\n'
        "def connect() -> None:\n"
        '    """2D weight matrix [src_neuron][dst_neuron]."""\n',
        encoding="utf-8",
    )

    output = tmp_path / "API_REFERENCE.md"

    generate_markdown(src_dir, output)

    rendered = output.read_text(encoding="utf-8")
    assert "&#91;src_neuron&#93;&#91;dst_neuron&#93;" in rendered
    assert "[dst_neuron]" not in rendered


def test_generate_markdown_excludes_private_symbols(tmp_path: Path) -> None:
    """The public API reference must omit underscore-prefixed symbols."""
    src_dir = tmp_path / "src" / "sc_neurocore"
    package_dir = src_dir / "core"
    package_dir.mkdir(parents=True)
    (package_dir / "surface.py").write_text(
        '"""Surface module."""\n\n'
        "class PublicApi:\n"
        '    """Documented public class."""\n'
        "    def run(self) -> None:\n"
        '        """Run the API."""\n'
        "    def _prepare(self) -> None:\n"
        '        """Prepare an internal state."""\n\n'
        "class _InternalApi:\n"
        '    """Internal class."""\n\n'
        "def public_function() -> None:\n"
        '    """Documented public function."""\n\n'
        "def _private_function() -> None:\n"
        '    """Internal function."""\n',
        encoding="utf-8",
    )

    rendered = build_markdown(src_dir)

    assert "PublicApi" in rendered
    assert "**run**()" in rendered
    assert "public_function" in rendered
    assert "_prepare" not in rendered
    assert "_InternalApi" not in rendered
    assert "_private_function" not in rendered


def _write_documented_source(tmp_path: Path) -> Path:
    """Create a minimal documented ``sc_neurocore`` source tree for tests."""
    src_dir = tmp_path / "src" / "sc_neurocore"
    package_dir = src_dir / "core"
    package_dir.mkdir(parents=True)
    (package_dir / "stable.py").write_text(
        '"""Stable public module."""\n\n'
        "class StableApi:\n"
        '    """Documented public class."""\n'
        "    def run(self) -> None:\n"
        '        """Run the API."""\n',
        encoding="utf-8",
    )
    return src_dir


def test_build_markdown_is_deterministic(tmp_path: Path) -> None:
    """Repeated builds of the same tree must be byte-identical (drift-gate safe)."""
    src_dir = _write_documented_source(tmp_path)

    first = build_markdown(src_dir)
    second = build_markdown(src_dir)

    assert first == second
    assert first.endswith("\n")
    assert "Module `core.stable`" in first


def test_check_markdown_detects_fresh_stale_and_missing(tmp_path: Path) -> None:
    """The freshness check must accept an up-to-date file and reject drift/absence."""
    src_dir = _write_documented_source(tmp_path)
    output = tmp_path / "API_REFERENCE.md"

    assert check_markdown(src_dir, output) is False  # not yet generated

    generate_markdown(src_dir, output)
    assert check_markdown(src_dir, output) is True

    output.write_text(output.read_text(encoding="utf-8") + "drift\n", encoding="utf-8")
    assert check_markdown(src_dir, output) is False


def test_reference_keeps_its_year_until_a_public_declaration_changes(tmp_path: Path) -> None:
    """A new calendar year alone must leave the published page and its date intact."""
    src = _write_documented_source(tmp_path)
    out = tmp_path / "API_REFERENCE.md"
    generate_markdown(src, out)
    current = datetime.now(UTC).year
    page = out.read_text(encoding="utf-8")
    assert page.startswith("<!--\n")
    assert page.splitlines()[1].split(": ") == ["SPDX-License-Identifier", "AGPL-3.0-or-later"]
    assert f"© Concepts 1996–{current} Miroslav Šotek" in page
    assert f"© Code 2020–{current} Miroslav Šotek" in page
    assert "-->\n\n# SC-NeuroCore API Reference\n" in page
    earlier = page.replace(f"–{current} Miroslav", "–2026 Miroslav")
    out.write_text(earlier, encoding="utf-8")
    before = out.stat().st_mtime_ns
    assert check_markdown(src, out)
    generate_markdown(src, out)
    assert out.read_text(encoding="utf-8") == earlier
    assert out.stat().st_mtime_ns == before

    source = src / "core/stable.py"
    source.write_text(
        source.read_text(encoding="utf-8").replace("StableApi", "RevisedApi"), encoding="utf-8"
    )
    assert not check_markdown(src, out)
    generate_markdown(src, out)
    assert out.read_text(encoding="utf-8") == page.replace("StableApi", "RevisedApi")
    assert check_markdown(src, out)


def test_repo_api_reference_stays_fresh() -> None:
    """The committed docs/API_REFERENCE.md must match the generator (the CI gate)."""
    assert main(["--check"]) == 0


def _cli_project(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Place the actual CLI and validation module in an isolated project layout.

    Parameters
    ----------
    tmp_path : Path
        Owned temporary directory outside the shared checkout.

    Returns
    -------
    tuple[Path, Path, Path]
        Script, validation source and expected script-relative output path.
    """
    repo = Path(__file__).resolve().parents[1]
    project = tmp_path / "project with spaces"
    (project / "docs").mkdir(parents=True)
    script = project / "scripts/generate_docs.py"
    source = project / "src/sc_neurocore/_native/learning_validation.py"
    for relative in (
        script.relative_to(project),
        source.relative_to(project),
        Path("tools/header_year.py"),
    ):
        destination = project / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((repo / relative).read_bytes())
    return script, source, project / "docs/API_REFERENCE.md"


def _run_generator(script: Path, cwd: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    """Execute the actual command from outside its project root.

    Parameters
    ----------
    script : Path
        Unmodified production generator in its isolated project layout.
    cwd : Path
        Unrelated working directory, which must not determine source or output.
    *arguments : str
        Public CLI arguments.

    Returns
    -------
    subprocess.CompletedProcess[str]
        Actual exit status and captured output, including CLI error lines.
    """
    return subprocess.run(
        [sys.executable, str(script), *arguments],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
        timeout=time_limit(600),
    )


@pytest.mark.parametrize("state", ["missing", "output-drift", "source-drift"])
def test_main_reports_stale_reference(tmp_path: Path, state: str) -> None:
    """The real CLI rejects missing or stale docs without creating or rewriting them."""
    script, source, output = _cli_project(tmp_path)
    if state != "missing":
        generated = _run_generator(script, tmp_path)
        assert generated.returncode == 0, generated.stdout + generated.stderr
        if state == "output-drift":
            output.write_text(output.read_text(encoding="utf-8") + "drift\n", encoding="utf-8")
        else:
            original = source.read_text(encoding="utf-8")
            changed = original.replace(
                "Return an integer after rejecting booleans and non-integral values.",
                "Validate the updated integer contract.",
            )
            assert changed != original
            source.write_text(changed, encoding="utf-8")
        os.utime(output, ns=(1_000_000_000, 1_000_000_000))
    before = (output.read_bytes(), output.stat().st_mtime_ns) if output.exists() else None

    checked = _run_generator(script, tmp_path, "--check")

    assert checked.returncode == 1, checked.stdout + checked.stderr
    assert f"::error::{output} is stale;" in checked.stdout
    assert checked.stderr == ""
    after = (output.read_bytes(), output.stat().st_mtime_ns) if output.exists() else None
    assert after == before


@pytest.mark.parametrize("state", ["missing", "output-drift"])
def test_main_regenerates_reference_by_default(tmp_path: Path, state: str) -> None:
    """The real default command creates or replaces docs at its script-relative root."""
    script, _, output = _cli_project(tmp_path)
    if state == "output-drift":
        output.write_text("stale reference\n", encoding="utf-8")

    generated = _run_generator(script, tmp_path)

    assert generated.returncode == 0, generated.stdout + generated.stderr
    assert str(output) in generated.stdout
    rendered = output.read_text(encoding="utf-8")
    assert "SC-NeuroCore API Reference" in rendered
    assert "### Function `require_integral(*, name, value)`" in rendered
    assert "stale reference" not in rendered
    checked = _run_generator(script, tmp_path, "--check")
    assert checked.returncode == 0, checked.stdout + checked.stderr
    assert f"{output} is up to date" in checked.stdout


def test_main_checks_fresh_reference_without_writing(tmp_path: Path) -> None:
    """Fresh-check success preserves both generated bytes and the actual file mtime."""
    script, _, output = _cli_project(tmp_path)
    generated = _run_generator(script, tmp_path)
    assert generated.returncode == 0, generated.stdout + generated.stderr
    os.utime(output, ns=(1_000_000_000, 1_000_000_000))
    before = (output.read_bytes(), output.stat().st_mtime_ns)

    checked = _run_generator(script, tmp_path, "--check")

    assert checked.returncode == 0, checked.stdout + checked.stderr
    assert f"{output} is up to date" in checked.stdout
    assert checked.stderr == ""
    assert (output.read_bytes(), output.stat().st_mtime_ns) == before


@pytest.mark.parametrize(
    ("declaration", "expected"),
    [
        ("def dispatch(*, name, value):", ["*", "name", "value"]),
        ("def dispatch(value, /):", ["value", "/"]),
        (
            "def dispatch(value, /, fallback, *, name):",
            ["value", "/", "fallback", "*", "name"],
        ),
        (
            "def dispatch(value, *items, name=None, **labels):",
            ["value", "*items", "name", "**labels"],
        ),
        ("def dispatch(**options):", ["**options"]),
        ("def dispatch(self, *, value):", ["self", "*", "value"]),
        ("def dispatch():", []),
    ],
    ids=[
        "required-keyword-only",
        "positional-only",
        "mixed-positional-and-keyword",
        "variadic-with-keyword",
        "variadic-keyword",
        "module-parameter-named-self",
        "no-parameters",
    ],
)
def test_generated_function_signatures_preserve_parameter_kinds(
    tmp_path: Path, declaration: str, expected: list[str]
) -> None:
    """All Python parameter kinds survive public parsing and file generation."""
    source = tmp_path / "dispatch.py"
    source.write_text(declaration + '\n    """Dispatch the supplied values."""\n', encoding="utf-8")

    classes, functions = parse_file(source)
    output = tmp_path / "reference.md"
    generate_markdown(tmp_path, output)

    assert classes == []
    assert len(functions) == 1
    assert functions[0]["args"] == expected
    assert f"### Function `dispatch({', '.join(expected)})`" in output.read_text(encoding="utf-8")


def test_generated_method_signatures_preserve_bound_and_static_contracts(
    tmp_path: Path,
) -> None:
    """Method headers omit bound receivers and retain static parameters and markers."""
    source = tmp_path / "collector.py"
    source.write_text(
        '''class Collector:
    """Collect explicitly labelled samples."""

    def __init__(self, /, *, name):
        """Create a named collection."""

    def submit(self, sample, /, channel, *items, required, **options):
        """Submit one sample and optional additional items."""

    @classmethod
    def create(cls, /, *, name):
        """Construct a collection by name."""

    @staticmethod
    def decode(self, /, *, mode):
        """Decode a payload whose parameter happens to be named self."""

    def reset(self):
        """Discard collected samples."""

    def keyword(self, *, value):
        """Record a keyword-only value."""

    def variadic(*items):
        """Receive the bound instance and any supplied items."""
''',
        encoding="utf-8",
    )

    classes, functions = parse_file(source)
    rendered = build_markdown(tmp_path)

    assert functions == []
    assert len(classes) == 1
    assert {method["name"]: method["args"] for method in classes[0]["methods"]} == {
        "__init__": ["*", "name"],
        "submit": ["sample", "/", "channel", "*items", "required", "**options"],
        "create": ["*", "name"],
        "decode": ["self", "/", "*", "mode"],
        "reset": [],
        "keyword": ["*", "value"],
        "variadic": ["*items"],
    }
    assert r"- **__init__**(\*, name)" in rendered
    assert r"- **submit**(sample, /, channel, \*items, required, \*\*options)" in rendered
    assert r"- **create**(\*, name)" in rendered
    assert r"- **decode**(self, /, \*, mode)" in rendered
    assert "- **reset**()" in rendered


@pytest.mark.parametrize(
    "name",
    ["require_integral", "require_bool", "require_finite_float", "require_u32_seed"],
)
def test_real_validation_headers_include_required_keyword_arguments(name: str) -> None:
    """The actual validation declarations and committed headers retain name and value."""
    repo = Path(__file__).resolve().parents[1]
    source = repo / "src/sc_neurocore/_native/learning_validation.py"

    _, functions = parse_file(source)

    function = next(item for item in functions if item["name"] == name)
    assert function["args"] == ["*", "name", "value"]
    assert f"### Function `{name}(*, name, value)`" in (repo / "docs/API_REFERENCE.md").read_text(
        encoding="utf-8"
    )
