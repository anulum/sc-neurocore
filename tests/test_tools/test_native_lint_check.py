# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the lint of the Rust crates and Go modules outside the engine

"""The real linters read small crates and modules, and every manifest of the repository has a place."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from tools.native_lint_check import ELSEWHERE, crates, go_folders, main, tracked

ROOT = Path(__file__).resolve().parents[2]

CRATE = """[package]
name = "small"
version = "0.1.0"
edition = "2021"

[lib]
path = "lib.rs"
"""
CLEAN = """/// Return the first byte.
pub fn first(bytes: &[u8; 2]) -> u8 {
    // SAFETY: the array holds two bytes.
    unsafe { *bytes.as_ptr() }
}
"""
MODULE = """package small

import "fmt"

// Name writes a number.
func Name(number int) string {
	return fmt.Sprintf("%d", number)
}
"""


def _repository(root: Path, files: dict[str, str]) -> Path:
    """Write files into a new repository and track them."""
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "--", *files], cwd=root, check=True)
    return root


@pytest.mark.parametrize(
    ("source", "said"),
    [
        (CLEAN, None),
        (
            CLEAN.replace("    // SAFETY: the array holds two bytes.\n", ""),
            "missing a safety comment",
        ),
        (CLEAN.replace("bytes: &[u8; 2]", "bytes : &[u8; 2]"), "-pub fn first(bytes : &[u8; 2])"),
        (CLEAN.replace("u8 {\n", "u8 {\n    let unused = 1;\n"), "unused variable"),
    ],
    ids=["clean", "unsafe-without-a-reason", "another-format", "warning"],
)
def test_a_crate_passes_only_without_a_finding(
    tmp_path: Path, capfd: pytest.CaptureFixture[str], source: str, said: str | None
) -> None:
    """Cargo itself reads the crate, and the command names the one with a finding."""
    assert shutil.which("cargo") is not None, "Cargo is needed to lint a crate"
    root = _repository(tmp_path, {"small/Cargo.toml": CRATE, "small/lib.rs": source})
    lock = ["cargo", "generate-lockfile", "--offline", "--manifest-path", "small/Cargo.toml"]
    subprocess.run(lock, cwd=root, check=True, capture_output=True)
    assert main(["rust", "--repo", str(root)]) == (said is not None)
    answer = capfd.readouterr()
    if said is None:
        assert "No finding in 1 places with rust source." in answer.out
    else:
        assert said in answer.out + answer.err
        assert "1 of 1 have findings: small/Cargo.toml" in answer.err


@pytest.mark.parametrize(
    ("source", "said"),
    [
        (MODULE, None),
        (MODULE.replace("\treturn", "    return"), "small.go"),
        (MODULE.replace('"%d"', '"%s"'), "has arg number of wrong type int"),
    ],
    ids=["clean", "another-format", "wrong-verb"],
)
def test_a_module_passes_only_without_a_finding(
    tmp_path: Path, capfd: pytest.CaptureFixture[str], source: str, said: str | None
) -> None:
    """Go itself reads each module and the program outside them; an inner module counts on its own."""
    assert shutil.which("go") is not None, "Go is needed to lint a module"
    files = {
        "outer/go.mod": "module example.test/outer\n\ngo 1.24\n",
        "outer/outer.go": MODULE.replace("small", "outer"),
        "outer/inner/go.mod": "module example.test/inner\n\ngo 1.24\n",
        "outer/inner/small.go": source,
        "program/main.go": "package main\n\nfunc main() {}\n",
    }
    assert main(["go", "--repo", str(_repository(tmp_path, files))]) == (said is not None)
    answer = capfd.readouterr()
    if said is None:
        assert "No finding in 3 places with go source." in answer.out
    else:
        assert said in answer.out + answer.err
        assert "1 of 3 have findings: outer/inner" in answer.err


@pytest.mark.parametrize("language", ["rust", "go"])
def test_a_repository_without_a_manifest_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], language: str
) -> None:
    """Nothing to lint is no clean result, and the workspace of the engine does not count."""
    root = _repository(tmp_path, {"Cargo.toml": "[workspace]\n"})
    assert main([language, "--repo", str(root)]) == 1
    assert "nothing to lint" in capsys.readouterr().err


def test_every_crate_is_linted_or_left_out_with_a_reason() -> None:
    """No entry of the exceptions is stale, and none hides a crate that is read by nobody else."""
    manifests = tracked(ROOT, "Cargo.toml")
    assert set(ELSEWHERE) <= set(manifests)
    assert sorted([*crates(ROOT), *ELSEWHERE]) == manifests
    assert len(crates(ROOT)) >= 14


def test_every_go_file_belongs_to_one_linted_folder() -> None:
    """The modules and the program outside them hold each tracked Go file once."""
    folders = go_folders(ROOT)
    files = sorted(f"{folder}/{name}" for folder, names in folders.items() for name in names)
    assert files == tracked(ROOT, "*.go")
    assert all(folders.values())
    assert "tools/godoc_coverage" in folders and len(folders) >= 6


def test_the_hosted_runs_lint_both_languages() -> None:
    """The Rust step follows the installation of HDF5, which the recording reader links."""
    workflows = ROOT / ".github/workflows"
    engine = yaml.safe_load((workflows / "v3-engine.yml").read_text(encoding="utf-8"))
    steps = [str(step.get("run", "")) for step in engine["jobs"]["rust-lint"]["steps"]]
    place = steps.index("python3 tools/native_lint_check.py rust")
    assert any("libhdf5-dev" in step for step in steps[:place])
    main_workflow = yaml.safe_load((workflows / "ci.yml").read_text(encoding="utf-8"))
    runs = [str(step.get("run", "")) for step in main_workflow["jobs"]["lint"]["steps"]]
    assert any("python tools/native_lint_check.py go\n" in run for run in runs)
