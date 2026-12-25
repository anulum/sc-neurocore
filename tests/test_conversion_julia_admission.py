# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Admission of Julia settings before Julia starts

"""Real settings are admitted once, and again after every change; Julia does not start."""

from __future__ import annotations

import importlib.metadata
import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.julia_runtimes import require_julia_runtime
from tools.host_limits import time_limit

_ROOT = Path(__file__).resolve().parents[1]
_ASK = """
import json, os, sys
from pathlib import Path
from sc_neurocore.conversion.if_julia_configuration import julia_configuration

def ask():
    try:
        return list(julia_configuration())
    except RuntimeError as refusal:
        return str(refusal)

project = Path(os.environ["PYTHON_JULIACALL_PROJECT"]) / "Project.toml"
said = [ask(), ask()]
state = project.stat()
project.write_text(project.read_text().replace("compat", "Compat"))
os.utime(project, ns=(state.st_atime_ns, state.st_mtime_ns))
said.append(ask())
os.utime(project, ns=(state.st_atime_ns, state.st_mtime_ns + 1_000_000_000))
said.append(ask())
assert "juliacall" not in sys.modules
print(json.dumps(said))
"""
_CONFLICT = "Julia IF replay: Python -X or environment startup options conflict"
_VERSIONS = "Julia IF replay: PythonCall and JuliaCall versions must match exactly"


@dataclass(frozen=True)
class _Settings:
    """An installed Julia, a locked project and the settings that name them."""

    executable: Path
    project: Path
    environment: Mapping[str, str]

    def ask(self, *options: str, **changes: str) -> list[object]:
        """Return what a new Python with ``-X`` options says to four admissions."""
        flags: Sequence[str] = [part for option in options for part in ("-X", option)]
        done = subprocess.run(
            [sys.executable, *flags, "-c", _ASK],
            cwd=_ROOT,
            env={**self.environment, **changes},
            capture_output=True,
            text=True,
            check=True,
            timeout=time_limit(120),
        )
        said: list[object] = json.loads(done.stdout.splitlines()[-1])
        return said


@pytest.fixture
def settings(tmp_path: Path) -> _Settings:
    """Lock a project to the installed JuliaCall and link to the installed Julia."""
    executable = require_julia_runtime("1.11")
    link = tmp_path / "julia"
    link.symlink_to(executable)
    project = tmp_path / "project"
    project.mkdir()
    version = importlib.metadata.version("juliacall")
    (project / "Project.toml").write_text(f'[compat]\nPythonCall = "={version}"\n')
    (project / "Manifest.toml").write_text(f'[[deps.PythonCall]]\nversion = "{version}"\n')
    kept = {name: value for name, value in os.environ.items() if "JULIA" not in name}
    return _Settings(
        executable.resolve(),
        project.resolve(),
        {
            **kept,
            "PYTHONPATH": str(_ROOT / "src"),
            "PYTHON_JULIACALL_EXE": str(link),
            "PYTHON_JULIACALL_PROJECT": str(project),
            "PYTHON_JULIACALL_THREADS": "1",
            "PYTHON_JULIACALL_HANDLE_SIGNALS": "yes",
            "JULIA_CONDAPKG_BACKEND": "Null",
            "JULIA_PKG_OFFLINE": "true",
        },
    )


def test_an_admission_holds_until_a_file_it_read_changes(settings: _Settings) -> None:
    """The resolved paths are given again without reading, until the project has a new time."""
    paths = [str(settings.executable), str(settings.project)]
    assert settings.ask() == [paths, paths, paths, _VERSIONS]


def test_options_that_repeat_the_settings_are_admitted(settings: _Settings) -> None:
    """An option on the command line may name the same value as the environment."""
    options = [
        f"juliacall-exe={settings.environment['PYTHON_JULIACALL_EXE']}",
        f"juliacall-project={settings.environment['PYTHON_JULIACALL_PROJECT']}",
        "juliacall-threads=1",
        "juliacall-handle-signals=yes",
        "juliacall-init=yes",
    ]
    assert settings.ask(*options)[0] == [str(settings.executable), str(settings.project)]


@pytest.mark.parametrize(
    "option",
    [
        "juliacall-exe=/absent/julia",
        "juliacall-project=/absent/project",
        "juliacall-threads=2",
        "juliacall-handle-signals=no",
        "juliacall-init=no",
        "juliacall-exe",
    ],
)
def test_an_option_that_contradicts_the_settings_is_refused(
    settings: _Settings, option: str
) -> None:
    """JuliaCall would follow the option, and a refusal is never kept for the next call."""
    assert settings.ask(option) == [_CONFLICT, _CONFLICT, _VERSIONS, _VERSIONS]


def test_a_setting_that_keeps_julia_from_starting_is_refused(settings: _Settings) -> None:
    """The start of Julia can also be switched off in the environment."""
    assert settings.ask(PYTHON_JULIACALL_INIT="no")[0] == _CONFLICT
