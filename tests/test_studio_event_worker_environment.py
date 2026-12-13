# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — operator event worker configuration and its worker environment

"""Check the operator's event worker selections and the environment they produce.

The configuration only validates operator paths and builds the worker
environment, so ordinary files stand in for the native libraries and
executables. No decoder is loaded or run.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from sc_neurocore.studio.platform.storage_event_worker_configuration import (
    EventJuliaRuntime,
    EventWorkerConfiguration,
)


def _file(path: Path, *, executable: bool = False) -> Path:
    """Create an ordinary file, optionally executable.

    Parameters
    ----------
    path : pathlib.Path
        File to create.
    executable : bool
        Whether the owner may execute it.

    Returns
    -------
    pathlib.Path
        The created file.
    """
    path.write_bytes(b"\0")
    path.chmod(0o755 if executable else 0o644)
    return path


def _project(path: Path) -> Path:
    """Create a Julia project directory with its ``Project.toml``.

    Parameters
    ----------
    path : pathlib.Path
        Directory to create.

    Returns
    -------
    pathlib.Path
        The created project directory.
    """
    path.mkdir()
    (path / "Project.toml").write_text("", encoding="utf-8")
    return path


def test_a_root_alone_exports_only_the_root_and_the_input_limit(tmp_path: Path) -> None:
    """Without native selections the worker receives two settings and no thread override."""
    configuration = EventWorkerConfiguration(dataset_root=tmp_path, input_max_bytes=1024)
    assert configuration.environment() == {
        "SC_NEUROCORE_STUDIO_DATASET_ROOT": str(tmp_path),
        "SC_NEUROCORE_STUDIO_EVENT_INPUT_MAX_BYTES": "1024",
    }


def test_every_native_selection_reaches_its_own_variable(tmp_path: Path) -> None:
    """Each declared library, executable and runtime maps to one worker variable."""
    library = _file(tmp_path / "library.so")
    executable = _file(tmp_path / "decoder", executable=True)
    julia = EventJuliaRuntime(
        executable=executable, project=_project(tmp_path / "project"), handle_signals="no"
    )
    configuration = EventWorkerConfiguration(
        dataset_root=tmp_path,
        rust_library=library,
        mojo_library=library,
        go_library=library,
        dvs_go_executable=executable,
        shd_go_library=library,
        shd_rust_library=library,
        shd_mojo_executable=executable,
        shd_mojo_hdf5_library=library,
        shd_julia_executable=executable,
        shd_julia_hdf5_library=library,
        julia=julia,
    )
    assert configuration.environment() == {
        "SC_NEUROCORE_STUDIO_DATASET_ROOT": str(tmp_path),
        "SC_NEUROCORE_STUDIO_EVENT_INPUT_MAX_BYTES": str(64 * 1024 * 1024),
        "SC_NEUROCORE_DATASET_RUST_LIBRARY": str(library),
        "SC_NEUROCORE_DATASET_MOJO_LIBRARY": str(library),
        "SC_NEUROCORE_DATASET_GO_LIBRARY": str(library),
        "SC_NEUROCORE_SHD_GO_LIBRARY": str(library),
        "SC_NEUROCORE_SHD_RUST_LIBRARY": str(library),
        "SC_NEUROCORE_SHD_JULIA_EXE": str(executable),
        "SC_NEUROCORE_SHD_JULIA_HDF5_LIBRARY": str(library),
        "SC_NEUROCORE_SHD_MOJO_EXE": str(executable),
        "SC_NEUROCORE_SHD_MOJO_HDF5_LIBRARY": str(library),
        "SC_NEUROCORE_DVS_GO_EXE": str(executable),
        "SC_NEUROCORE_DATASET_JULIA_ENABLED": "1",
        "PYTHON_JULIACALL_EXE": str(executable),
        "PYTHON_JULIACALL_PROJECT": str(tmp_path / "project"),
        "PYTHON_JULIACALL_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHON_JULIACALL_HANDLE_SIGNALS": "no",
    }


@pytest.mark.parametrize("backend", ["rust", "julia", "mojo"])
def test_each_dvs_executable_selection_is_exported(tmp_path: Path, backend: str) -> None:
    """One DVS executable is exported under its backend's variable."""
    executable = _file(tmp_path / "dvs", executable=True)
    configuration = EventWorkerConfiguration.model_validate(
        {"dataset_root": tmp_path, f"dvs_{backend}_executable": executable}
    )
    assert configuration.environment()[f"SC_NEUROCORE_DVS_{backend.upper()}_EXE"] == str(executable)


def test_unavailable_or_ambiguous_selections_are_refused(tmp_path: Path) -> None:
    """Missing roots, libraries and executables and a double DVS selection are refused."""
    library = _file(tmp_path / "library.so")
    executable = _file(tmp_path / "decoder", executable=True)
    plain = _file(tmp_path / "plain")
    refused: list[tuple[dict[str, object], str]] = [
        ({"dataset_root": tmp_path / "absent"}, "dataset root is unavailable"),
        ({"dataset_root": tmp_path, "rust_library": tmp_path / "absent.so"}, "native library"),
        ({"dataset_root": tmp_path, "shd_julia_executable": plain}, "SHD worker Julia executable"),
        (
            {"dataset_root": tmp_path, "shd_mojo_hdf5_library": library},
            "requires a Mojo executable",
        ),
        (
            {
                "dataset_root": tmp_path,
                "dvs_go_executable": executable,
                "dvs_rust_executable": executable,
            },
            "one native executable selection",
        ),
        ({"dataset_root": tmp_path, "dvs_mojo_executable": plain}, "DVS worker Mojo executable"),
    ]
    for fields, message in refused:
        with pytest.raises(ValidationError, match=message):
            EventWorkerConfiguration.model_validate(fields)


def test_a_julia_runtime_needs_an_executable_and_a_project(tmp_path: Path) -> None:
    """The declared runtime must be executable and its project must hold ``Project.toml``."""
    executable = _file(tmp_path / "julia", executable=True)
    project = _project(tmp_path / "project")
    with pytest.raises(ValidationError, match="Julia executable is unavailable"):
        EventJuliaRuntime(
            executable=_file(tmp_path / "plain"), project=project, handle_signals="yes"
        )
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValidationError, match="Julia project is unavailable"):
        EventJuliaRuntime(executable=executable, project=empty, handle_signals="yes")
    runtime = EventJuliaRuntime(executable=executable, project=project, handle_signals="yes")
    assert runtime.handle_signals == "yes"
