# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (main_cli) from former test_build_accel_backends.py

"""The command line of the accelerator backend builder: summaries, required backends, languages.

Each case starts the program in a small repository of its own and lets the installed compilers build there.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from tests.benchmark_program import compiler_works
from tools.host_limits import time_limit

_TOOL = Path(__file__).resolve().parents[2] / "tools" / "build_accel_backends.py"
_GO = """package main

import "C"

//export {name}_c
func {name}_c() C.int {{ return 7 }}

func main() {{}}
"""
_MOJO = """@export
def {name}_c() -> Int64:
    return 7
"""


def _repository(root: Path, *go: str, mojo: tuple[str, ...] = ()) -> Path:
    """Write a repository with the builder and with kernels that a model of the same name opens.

    Parameters
    ----------
    root : Path
        An empty folder.
    *go : str
        Names of the Go kernels.
    mojo : tuple[str, ...], default=()
        Names of the Mojo kernels.

    Returns
    -------
    Path
        The folder ``accel`` of the package.
    """
    accel = root / "src/sc_neurocore/accel"
    models = accel.parent / "neurons/models"
    (root / "tools").mkdir(parents=True)
    shutil.copyfile(_TOOL, root / "tools" / _TOOL.name)
    models.mkdir(parents=True)
    (accel / "go").mkdir(parents=True)
    (accel / "go/go.mod").write_text("module example.org/accel\n\ngo 1.24\n", encoding="utf-8")
    kernels = [(name, "go", f"neurons/{name}", _GO) for name in go]
    kernels += [(name, "mojo", "kernels", _MOJO) for name in mojo]
    for name, language, folder, source in kernels:
        place = accel / language / folder
        place.mkdir(parents=True, exist_ok=True)
        (place / f"{name}.{language}").write_text(source.format(name=name), encoding="utf-8")
        path = ", ".join(f'"{part}"' for part in (language, *folder.split("/"), f"lib{name}.so"))
        (models / f"{name}_{language}.py").write_text(
            f"import os\nPATH = os.path.join(_ACCEL_ROOT, {path})\n", encoding="utf-8"
        )
    return accel


def _build(root: Path, *options: str) -> subprocess.CompletedProcess[str]:
    """Start the builder of a repository."""
    return subprocess.run(
        [sys.executable, str(root / "tools" / _TOOL.name), *options],
        capture_output=True,
        text=True,
        timeout=time_limit(900),
        check=False,
    )


def _expect_no_compiler(run: subprocess.CompletedProcess[str], name: str) -> None:
    """Check that a required library fails the run on a host whose compiler is absent or cannot run."""
    assert (run.returncode, run.stderr) == (1, f"REQUIRED backends failed to build: {name}\n")


def test_every_built_library_is_counted_and_a_header_that_differs_is_named(tmp_path: Path) -> None:
    """The tracked header stays as it is, and the build still succeeds."""
    accel = _repository(tmp_path, "theta", "adex")
    header = accel / "go/neurons/adex/libadex.h"
    header.write_text("/* another release */\n", encoding="utf-8")
    run = _build(tmp_path, "--language", "go", "--require", "theta,adex")
    if not compiler_works("go"):
        _expect_no_compiler(run, "adex, theta")
        return
    assert (run.returncode, run.stderr) == (0, "")
    assert "[go] discovered 2 backend target(s)\n" in run.stdout
    assert "built 2/2 backend libraries; 0 failed\n" in run.stdout
    assert run.stdout.endswith(
        "cgo headers that differ from the tracked ones (not written): adex\n"
    )
    assert header.read_text(encoding="utf-8") == "/* another release */\n"
    assert (accel / "go/neurons/theta/libtheta.so").read_bytes()[:4] == b"\x7fELF"


def test_a_source_that_does_not_compile_fails_the_run_only_when_it_is_required(
    tmp_path: Path,
) -> None:
    """The message of the compiler stands in the output."""
    accel = _repository(tmp_path, "theta")
    (accel / "go/neurons/theta/theta.go").write_text("package main\n\nfunc main() {", "utf-8")
    run = _build(tmp_path, "--language", "go")
    assert (run.returncode, run.stderr) == (0, "")
    assert "FAIL go:theta -> libtheta.so (" in run.stdout
    assert "syntax error" in run.stdout or not compiler_works("go")
    assert run.stdout.endswith("built 0/1 backend libraries; 1 failed\n")
    run = _build(tmp_path, "--language", "go", "--require", "theta")
    assert (run.returncode, run.stderr) == (1, "REQUIRED backends failed to build: theta\n")


def test_a_required_backend_that_no_model_opens_fails_the_run(tmp_path: Path) -> None:
    """Without the requirement a repository with nothing to build is no failure."""
    _repository(tmp_path)
    run = _build(tmp_path, "--language", "go")
    assert (run.returncode, run.stderr) == (0, "")
    assert run.stdout.endswith("built 0/0 backend libraries; 0 failed\n")
    run = _build(tmp_path, "--language", "go", "--require", "adex")
    assert (run.returncode, run.stderr) == (
        1,
        "REQUIRED backends were never discovered: ['adex']\n",
    )


def test_all_languages_are_built_in_order_with_the_mojo_command_that_was_given(
    tmp_path: Path,
) -> None:
    """A command that is not installed is named, and Go comes before Mojo."""
    _repository(tmp_path, mojo=("theta",))
    run = _build(tmp_path, "--language", "all", "--mojo-command", "no-such-mojo run mojo")
    assert (run.returncode, run.stderr) == (0, "")
    assert run.stdout.index("[go] discovered 0") < run.stdout.index("[mojo] discovered 1")
    assert "FAIL mojo:theta -> libtheta.so (toolchain missing: " in run.stdout
    assert "no-such-mojo" in run.stdout


def test_the_mojo_kernel_of_ermentrout_and_kopell_answers_to_the_name_of_its_model(
    tmp_path: Path,
) -> None:
    """Its source has the suffix ``_neuron``, the name that a workflow requires has none."""
    accel = _repository(tmp_path, mojo=("ermentrout_kopell_map_neuron",))
    run = _build(tmp_path, "--language", "mojo", "--require", "ermentrout_kopell_map")
    if not compiler_works("mojo"):
        _expect_no_compiler(run, "ermentrout_kopell_map_neuron")
        return
    assert (run.returncode, run.stderr) == (0, ""), run.stdout
    assert (accel / "mojo/kernels/libermentrout_kopell_map_neuron.so").is_file()
