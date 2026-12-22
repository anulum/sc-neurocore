# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the check on the next CPython

"""The compile check and the choice of test modules, on small real checkouts."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from tools.python_next import ROOT, compile_problems, main, runnable_modules, tracked_sources


def _checkout(root: Path, files: dict[str, str]) -> Path:
    """Write the files into a new git repository and track them."""
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    return root


def test_only_tracked_python_files_are_compiled(tmp_path: Path) -> None:
    """An untracked file and a file of another kind stay out of the check."""
    root = _checkout(tmp_path, {"a.py": "x = 1\n", "b/ž.py": "y = 2\n", "c.txt": "no\n"})
    (root / "untracked.py").write_bytes(b"def broken(:\n")
    assert tracked_sources(root) == [root / "a.py", root / "b/ž.py"]


def test_a_syntax_error_and_a_compiler_warning_are_problems(tmp_path: Path) -> None:
    """Both are named with their file; a clean file is not."""
    root = _checkout(
        tmp_path,
        {
            "clean.py": "x = 1\n",
            "nul.py": "x = 1\0\n",
            "syntax.py": "def broken(:\n",
            "warning.py": 'pattern = "\\d"\n',
        },
    )
    problems = compile_problems(tracked_sources(root))
    assert [Path(line.split(": ")[0]).name for line in problems] == [
        "nul.py",
        "syntax.py",
        "warning.py",
    ]


def test_compile_fails_on_a_problem_and_on_an_empty_checkout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A checkout without Python files would otherwise pass without a check."""
    clean = _checkout(tmp_path / "clean", {"a.py": "x = 1\n"})
    broken = _checkout(tmp_path / "broken", {"a.py": "def broken(:\n"})
    empty = _checkout(tmp_path / "empty", {"a.txt": "no\n"})
    assert [main(["compile"], root) for root in (clean, broken, empty)] == [0, 1, 1]
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "1 files, 0 with a problem"
    assert lines[-1] == "0 files, 0 with a problem"


def test_imports_are_followed_through_the_repository(tmp_path: Path) -> None:
    """A missing package counts wherever a file imports it on the way."""
    root = _checkout(
        tmp_path,
        {
            "src/sc_neurocore/__init__.py": "",
            "src/sc_neurocore/pure/__init__.py": "from . import leaf\n",
            "src/sc_neurocore/pure/leaf.py": "from ..pure import leaf\nimport json\n",
            "src/sc_neurocore/heavy.py": "import package_that_is_not_installed\n",
            "tools/__init__.py": "",
            "tools/reader.py": "from sc_neurocore.heavy import name\n",
            "tests/test_pure.py": "import pytest\nfrom sc_neurocore.pure.leaf import value\n",
            "tests/test_heavy.py": "import tools.reader\n",
            "tests/test_lazy.py": "def test_x():\n    import package_that_is_not_installed\n",
            "tests/helper.py": "",
        },
    )
    assert runnable_modules(root, "tests") == ["tests/test_lazy.py", "tests/test_pure.py"]


def test_select_prints_the_modules_and_fails_without_any(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An empty choice must not let pytest collect the whole suite."""
    root = _checkout(
        tmp_path,
        {
            "tests/some/test_pure.py": "import json\n",
            "tests/none/test_heavy.py": "import package_that_is_not_installed\n",
        },
    )
    assert main(["select", "tests/some"], root) == 0
    assert capsys.readouterr().out == "tests/some/test_pure.py\n"
    assert main(["select", "tests/none"], root) == 1


def _report(folder: Path, name: str, source: str) -> Path:
    """Run pytest on a small module and return the JUnit report it writes."""
    module = folder / "test_sample.py"
    module.write_bytes(source.encode("utf-8"))
    report = folder / f"{name}.xml"
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "addopts="]
    subprocess.run(
        [*command, f"--rootdir={folder}", f"--junitxml={report}", str(module)],
        cwd=folder,
        capture_output=True,
        check=False,
    )
    return report


def test_only_a_test_that_passes_on_the_supported_python_can_be_lost(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A test that fails or is skipped on both says nothing about the next Python."""
    common = "import pytest\ndef test_both(): pass\ndef test_broken(): assert 0\n"
    supported = _report(tmp_path, "supported", common + "def test_lost(): pass\n")
    skipping = "@pytest.mark.skip\ndef test_lost(): pass\n"
    following = _report(tmp_path, "next", common + skipping)
    assert main(["compare", str(supported), str(supported)]) == 0
    assert main(["compare", str(supported), str(following)]) == 1
    assert capsys.readouterr().out.splitlines() == [
        "2 pass on the supported Python, 0 lost",
        "test_sample::test_lost",
        "2 pass on the supported Python, 1 lost",
    ]


def test_a_comparison_without_a_passing_test_fails(tmp_path: Path) -> None:
    """Two runs that both collected nothing must not look like agreement."""
    empty = _report(tmp_path, "empty", "def test_broken(): assert 0\n")
    assert main(["compare", str(empty), str(empty)]) == 1


def test_the_command_line_selects_this_module() -> None:
    """The script runs from a checkout and finds its own test module."""
    result = subprocess.run(
        [sys.executable, "tools/python_next.py", "select", "tests/test_tools"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "tests/test_tools/test_python_next.py" in result.stdout.splitlines()
