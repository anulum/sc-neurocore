# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — benchmark programs started as a user starts them

"""Start a benchmark program of one neuron model as its user does, on a host that lacks what a test takes away.

A benchmark program finds its sources and its libraries below its own repository. The repository is therefore laid out
for the test: the program is a copy, byte for byte, every other file is a link to the checkout, and a library or an
installed distribution that the test withholds is really absent. The program runs in an interpreter of its own, bound to
one processor by ``taskset`` unless the test leaves that out, and answers with its exit code, its text and its report.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.accel.mojo.isa_baseline import MOJO_TARGET_CPU
from tests.studio_linked_installation import REPOSITORY, SOURCE_PACKAGE, linked_installation
from tests.studio_reduced_interpreter import reduced_interpreter
from tools.host_limits import time_limit

#: The lanes beside Python, in the order in which the programs measure them.
ACCELERATED_LANES = ("rust", "julia", "go", "mojo")
#: The lanes whose library is built from a source of the repository.
LIBRARY_LANES = ("go", "mojo")
#: The variable of the hosted runners that makes the absence of a lane a failure.
_REQUIRED = {lane: f"SC_NEUROCORE_REQUIRE_{lane.upper()}" for lane in ACCELERATED_LANES} | {
    "rust": "SC_NEUROCORE_REQUIRE_ENGINE"
}
#: The distribution that carries a lane in the interpreter.
_DISTRIBUTIONS = {"rust": "sc-neurocore-engine", "julia": "juliacall"}
#: What an interrupted copy leaves of a library: the first bytes of the file.
_CUT_OFF = b"\x7fELF"
#: What the programs read outside the package.
_LINKED_ENTRIES = ("Cargo.lock", "bridge", "docs", "engine", "hdl", "tests", "tools")
#: The two sentences with which the programs refuse a host that lacks lanes.
_MISSING = re.compile(r"(?:Missing required backend\(s\)|required backends unavailable): (.+)\n")


@dataclass(frozen=True)
class ProgramRun:
    """What one start of a benchmark program left behind.

    Attributes
    ----------
    returncode : int
        The exit code.
    output : str
        What the program printed.
    errors : str
        What it wrote to the standard error stream.
    report : dict[str, Any] | None
        The decoded report, or ``None`` when the program wrote no file.
    processors : list[int]
        The processors that the program was allowed to use.
    """

    returncode: int
    output: str
    errors: str
    report: dict[str, Any] | None
    processors: list[int]

    def written(self) -> dict[str, Any]:
        """Return the report of a run that must have written one.

        Returns
        -------
        dict[str, Any]
            The decoded report.
        """
        assert self.report is not None, self.output + self.errors
        return self.report


@dataclass(frozen=True)
class BenchmarkHost:
    """A repository laid out for one benchmark program and the interpreter that runs it.

    Attributes
    ----------
    repository : Path
        The top folder of the repository.
    kernel : str
        Name of the neuron model, which names its program, its sources and its libraries.
    interpreter : Path
        The interpreter.
    import_path : str
        The value of ``PYTHONPATH``.
    """

    repository: Path
    kernel: str
    interpreter: Path
    import_path: str

    @property
    def program(self) -> Path:
        """Return the program of the model.

        Returns
        -------
        Path
            Its file below ``benchmarks``.
        """
        return self.repository / "benchmarks" / _program_name(self.kernel)

    def source(self, lane: str) -> Path:
        """Return the source file of a lane.

        Parameters
        ----------
        lane : str
            ``"go"``, ``"mojo"`` or ``"safety"`` for the Rust safety module.

        Returns
        -------
        Path
            The file in this repository.
        """
        return self.repository / "src/sc_neurocore" / _sources(self.kernel)[lane]

    def library(self, lane: str) -> Path:
        """Return where the library of a lane belongs.

        Parameters
        ----------
        lane : str
            ``"go"`` or ``"mojo"``.

        Returns
        -------
        Path
            The file beside the source of the lane. It need not exist.
        """
        return self.source(lane).with_name(_library_name(self.kernel))

    def build_library(self, lane: str) -> None:
        """Build the library of a lane from the source in this repository, or skip without the compiler.

        Parameters
        ----------
        lane : str
            ``"go"`` or ``"mojo"``.
        """
        if not compiler_works(lane):
            pytest.skip(f"the {lane} command is not installed or cannot run on this processor")
        source, library = self.source(lane), self.library(lane)
        # A Go build writes a C header beside its library. The header beside the source is a link to the checkout.
        with tempfile.TemporaryDirectory(dir=self.repository) as folder:
            built = Path(folder) / library.name
            command = {
                # Without the folder in its products Go compiles the shared packages once for all tests.
                "go": ["go", "build", "-trimpath", "-buildvcs=false", "-buildmode=c-shared"],
                "mojo": ["mojo", "build", "--emit", "shared-lib", "--target-cpu", MOJO_TARGET_CPU],
            }[lane]
            compiled = subprocess.run(
                [*command, "-o", str(built), source.name],
                cwd=source.parent,
                capture_output=True,
                text=True,
                timeout=time_limit(600),
                check=False,
            )
            assert compiled.returncode == 0, compiled.stderr
            library.unlink(missing_ok=True)
            shutil.move(built, library)

    def provide_library(self, lane: str) -> None:
        """Make sure that a library is there: linked from the checkout, or built here.

        Parameters
        ----------
        lane : str
            ``"go"`` or ``"mojo"``.
        """
        if not self.library(lane).is_file():
            self.build_library(lane)

    def damage_library(self, lane: str) -> None:
        """Put a file in the place of a library that no loader accepts, as an interrupted copy leaves it.

        Parameters
        ----------
        lane : str
            ``"go"`` or ``"mojo"``.
        """
        library = self.library(lane)
        library.unlink(missing_ok=True)
        library.write_bytes(_CUT_OFF)

    def has_library(self, lane: str) -> bool:
        """Say whether a library is there that was copied completely.

        Parameters
        ----------
        lane : str
            ``"go"`` or ``"mojo"``.

        Returns
        -------
        bool
            False where the file is absent or was damaged by the test.
        """
        library = self.library(lane)
        return library.is_file() and library.read_bytes() != _CUT_OFF

    @contextmanager
    def other_source(self, lane: str, written: str, instead: str) -> Iterator[None]:
        """Replace one passage in this repository's copy of a source for the time of the block.

        Parameters
        ----------
        lane : str
            ``"go"``, ``"mojo"`` or ``"safety"``.
        written : str
            A passage that stands in the source exactly once.
        instead : str
            What stands there for the time of the block.

        Yields
        ------
        None
            Nothing; the source is the original again afterwards.
        """
        source = self.source(lane)
        text = source.read_text(encoding="utf-8")
        assert text.count(written) == 1, f"{written!r} stands {text.count(written)} times"
        source.write_text(text.replace(written, instead), encoding="utf-8")
        try:
            yield
        finally:
            source.write_text(text, encoding="utf-8")

    def run(
        self,
        *options: str,
        pinned: bool = True,
        environment: Mapping[str, str] | None = None,
    ) -> ProgramRun:
        """Start the program with a new report file.

        Parameters
        ----------
        *options : str
            Further options of the program.
        pinned : bool, default=True
            Whether ``taskset`` binds the program to one processor. Without it the program needs a host that gives it
            more than one, else the test is skipped.
        environment : Mapping[str, str] | None, default=None
            Variables set for the program only.

        Returns
        -------
        ProgramRun
            Exit code, text and report.
        """
        processors = sorted(os.sched_getaffinity(0))
        binding: list[str] = []
        if pinned:
            # The programs of tests that run at the same time are spread over the processors.
            processors = [processors[os.getpid() % len(processors)]]
            binding = [_taskset(), "--cpu-list", str(processors[0])]
        elif len(processors) == 1:
            pytest.skip("this host gives a program one processor only")
        with tempfile.TemporaryDirectory(dir=self.repository) as folder:
            report = Path(folder) / "new" / "report.json"
            written = '"--json"' in self.program.read_text(encoding="utf-8")
            option = "--json" if written else "--output"
            arguments = [str(self.program), option, str(report), *options]
            completed = subprocess.run(
                [*binding, str(self.interpreter), *arguments],
                cwd=self.repository,
                env={
                    **os.environ,
                    "PYTHONPATH": self.import_path,
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "CARGO_TARGET_DIR": str(self.repository / "cargo-target"),
                    # The programs give Cargo 300 s for all safety modules. Without optimisation they need a third.
                    "CARGO_PROFILE_RELEASE_OPT_LEVEL": "0",
                    # A host may ask for coloured text, whose control characters would stand in the report.
                    "CARGO_TERM_COLOR": "never",
                    **(environment or {}),
                },
                capture_output=True,
                text=True,
                timeout=time_limit(900),
                check=False,
            )
            decoded = json.loads(report.read_text(encoding="utf-8")) if report.exists() else None
        return ProgramRun(
            completed.returncode, completed.stdout, completed.stderr, decoded, processors
        )

    def measure_what_is_here(self, *options: str) -> ProgramRun:
        """Measure every lane that this host has, as a user does who reads the refusal first.

        The program is started without any flag. When it refuses because of lanes that are not here, and the host is not
        obliged to have them, it is started again with ``--allow-unavailable-backends``. A library that is here has to
        load: the program must not call its lane missing.

        Parameters
        ----------
        *options : str
            Further options of the program, for example a shorter workload.

        Returns
        -------
        ProgramRun
            The run that measured.
        """
        self.provide_what_compiles()
        run = self.run(*options)
        refusal = _MISSING.fullmatch(run.output) if run.returncode == 2 else None
        if refusal is None:
            return run
        self.expect_absent(refusal[1].split(", "), run.output)
        return self.run("--allow-unavailable-backends", *options)

    def provide_what_compiles(self) -> None:
        """Provide the library of every lane whose compiler works here."""
        for lane in _built_lanes(self.kernel):
            if compiler_works(lane):
                self.provide_library(lane)

    def expect_absent(self, lanes: Iterable[str], said: str) -> None:
        """Check that lanes which a program calls missing are not here and that this host need not have them.

        Parameters
        ----------
        lanes : Iterable[str]
            The lanes that the program did not find.
        said : str
            What the program printed, for the message of a failure.
        """
        for lane in lanes:
            assert os.environ.get(_REQUIRED[lane]) != "1", said
            assert lane not in _built_lanes(self.kernel) or not self.has_library(lane), said


def compiler_works(lane: str) -> bool:
    """Say whether this host can build the library of a lane.

    The released Mojo compiler uses instructions that older processors lack. There it is installed, but the system ends
    it at once.

    Parameters
    ----------
    lane : str
        ``"go"`` or ``"mojo"``.

    Returns
    -------
    bool
        False where the command is absent or ends with the signal for an unknown instruction.
    """
    if shutil.which(lane) is None:
        return False
    question = {"go": ["go", "version"], "mojo": ["mojo", "--version"]}[lane]
    answer = subprocess.run(question, capture_output=True, timeout=time_limit(120), check=False)
    return answer.returncode != -signal.SIGILL


def _taskset() -> str:
    """Return the command that binds a program to a processor, or skip where it is not installed."""
    command = shutil.which("taskset")
    if command is None:
        pytest.skip("the taskset command is not installed")
    return command


def _program_name(kernel: str) -> str:
    """Return the file name of the program of a model. Models of a population have the shorter form."""
    names = (f"bench_model_{kernel}.py", f"bench_{kernel}.py", f"bench_{kernel}_mojo.py")
    return next(name for name in names if (REPOSITORY / "benchmarks" / name).is_file())


def _library_name(kernel: str) -> str:
    """Return the file name of the libraries of a model."""
    return "libchialvo.so" if kernel == "chialvo_map" else f"lib{kernel}.so"


def _in_own_folders(kernel: str) -> bool:
    """Say whether each lane of a model is a package of its own, with its library beside it."""
    return (SOURCE_PACKAGE / f"accel/go/{kernel}/{kernel}.go").is_file()


def _sources(kernel: str) -> dict[str, str]:
    """Return the sources of a model that a test may change, relative to the package."""
    safety = f"accel/rust/safety/{kernel}.rs"
    if _in_own_folders(kernel):
        lanes = {lane: f"accel/{lane}/{kernel}/{kernel}.{lane}" for lane in LIBRARY_LANES}
        return {**lanes, "safety": safety}
    places = {
        "go": (f"accel/go/neurons/{kernel}/{kernel}.go", f"accel/go/services/{kernel}.go"),
        "mojo": (f"accel/mojo/kernels/{kernel}.mojo", f"accel/mojo/neurons/{kernel}.mojo"),
    }
    lanes = {
        lane: next(name for name in names if (SOURCE_PACKAGE / name).is_file())
        for lane, names in places.items()
    }
    return {**lanes, "safety": safety}


def _built_lanes(kernel: str) -> list[str]:
    """Return the lanes with a library. A Go service has none: its program runs the source with the go command."""
    return [lane for lane in LIBRARY_LANES if "/services/" not in _sources(kernel)[lane]]


def _finders(kernel: str) -> list[str]:
    """Return the modules that look for a library beside their own file."""
    packages = [f"accel/{lane}/{kernel}/__init__.py" for lane in LIBRARY_LANES]
    return [f"accel/{kernel}.py", *(packages if _in_own_folders(kernel) else [])]


def benchmark_host(root: Path, kernel: str, *, without: Iterable[str] = ()) -> BenchmarkHost:
    """Lay out a repository with the benchmark program of one model.

    Parameters
    ----------
    root : Path
        An empty directory of the test.
    kernel : str
        Name of the neuron model, for example ``"theta"``.
    without : Iterable[str], default=()
        The lanes that the host lacks: ``"rust"`` and ``"julia"`` are left out of the interpreter, the libraries of
        ``"go"`` and ``"mojo"`` out of the repository.

    Returns
    -------
    BenchmarkHost
        The host. A library that the checkout has not built is absent as well.
    """
    lacking = set(without)
    assert lacking <= set(ACCELERATED_LANES), lacking
    repository = root / "repository"
    sources = _sources(kernel)
    libraries = {
        lane: str(Path(sources[lane]).with_name(_library_name(kernel))) for lane in LIBRARY_LANES
    }
    linked_installation(
        repository,
        real_files=[*sources.values(), *_finders(kernel)],
        # The pinned Mojo stays out, so that no program can touch the environment of the checkout.
        withheld=[*libraries.values(), "accel/rust/target", "accel/mojo/.pixi"],
    )
    for entry in _LINKED_ENTRIES:
        (repository / entry).symlink_to(REPOSITORY / entry)
    interpreter = Path(sys.executable)
    withheld = [_DISTRIBUTIONS[lane] for lane in _DISTRIBUTIONS if lane in lacking]
    if withheld:
        interpreter = reduced_interpreter(root / "environment", withheld=withheld)
    # The folder ``bridge`` holds the package of the engine, in some checkouts together with a built one.
    folders = ["src", "."] if "rust" in lacking else ["bridge", "src", "."]
    host = BenchmarkHost(
        repository,
        kernel,
        interpreter,
        os.pathsep.join(str(repository / folder) for folder in folders),
    )
    host.program.parent.mkdir()
    shutil.copyfile(REPOSITORY / "benchmarks" / host.program.name, host.program)
    # Some shared modules look for the libraries from their own place. A link would lead them into the checkout.
    for shared in (REPOSITORY / "benchmarks").glob("_*.py"):
        shutil.copyfile(shared, host.program.parent / shared.name)
    for lane, relative in libraries.items():
        built = REPOSITORY / "src/sc_neurocore" / relative
        if lane not in lacking and built.is_file():
            host.library(lane).symlink_to(built)
    return host


__all__ = [
    "ACCELERATED_LANES",
    "LIBRARY_LANES",
    "BenchmarkHost",
    "ProgramRun",
    "benchmark_host",
    "compiler_works",
]
