# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Kalman filter on hosts with some of its kernels

"""Filter on hosts that have none, one or an unusable one of the kernels."""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_neurocore.world_model._lgssm_backends import filter_native
from tests.studio_linked_installation import SOURCE_PACKAGE
from tests.test_world_model.kalman_filter_hosts import (
    LIBRARIES,
    bare_interpreter,
    give_engine,
    host,
    report,
    require_processor,
)
from tests.test_world_model.linear_gaussian_ssm_support import model

#: What a caller reads who asks for a kernel that this host does not have.
REFUSALS = {
    "rust": (
        "Rust LGSSM backend requested but the sc_neurocore_engine filter is unavailable; "
        "install a matching sc-neurocore-engine wheel."
    ),
    "julia": (
        "Julia LGSSM backend requested but juliacall or the predictive-model module is unavailable."
    ),
    "go": (
        "Go LGSSM backend requested but liblgssm.so is unavailable; build "
        "src/sc_neurocore/accel/go/lgssm/lgssm.go as a C shared library."
    ),
    "mojo": (
        "Mojo LGSSM backend requested but liblgssm.so is unavailable; build "
        "src/sc_neurocore/accel/mojo/world_model/lgssm.mojo as a shared library."
    ),
}
#: What a caller reads who hands a model to one kernel before it was loaded.
UNLOADED = {
    "rust": "Rust backend was selected without a loaded filter",
    "julia": "Julia backend was selected without a loaded module",
    "go": "Go backend was selected without a loaded library",
    "mojo": "Mojo backend was selected without a loaded library",
}
#: A shared library of something else.
ANOTHER = "int another_function(void) { return 1; }\n"


@pytest.fixture(scope="module")
def interpreter(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return an interpreter with neither the engine nor the Julia bridge."""
    return bare_interpreter(tmp_path_factory.mktemp("interpreter") / "bare")


def _assert_absent(installed: Path, interpreter: Path, name: str) -> None:
    """Require both refusals of one kernel, and Python from the automatic choice.

    Parameters
    ----------
    installed : Path
        The installation of the host.
    interpreter : Path
        Its interpreter.
    name : str
        The kernel that the host lacks.
    """
    seen = report(installed, interpreter, name)
    assert seen["asked"] == [REFUSALS[name]] * 2
    assert seen["alone"] == UNLOADED[name]
    assert seen["choice"] == "python"
    assert seen["auto"] == seen["python"]
    assert len(seen["python"][0]) == 5
    assert seen["engine"] == [False, False]
    assert seen["placeholder"] == "Rust LGSSM backend is not available"


@pytest.mark.parametrize("name", sorted(REFUSALS))
def test_a_host_without_kernels_names_what_is_missing(
    interpreter: Path, tmp_path: Path, name: str
) -> None:
    """The caller reads what to install or to build, and the automatic choice ends at Python."""
    _assert_absent(host(tmp_path), interpreter, name)


@pytest.mark.parametrize("name", sorted(LIBRARIES))
def test_a_library_without_the_filter_is_as_good_as_none(
    interpreter: Path, tmp_path: Path, name: str
) -> None:
    """A shared library that has no such function is not taken for the kernel."""
    _assert_absent(host(tmp_path, libraries={name: ANOTHER}), interpreter, name)


@pytest.mark.parametrize("name", sorted(LIBRARIES))
def test_a_file_that_is_no_library_is_as_good_as_none(
    interpreter: Path, tmp_path: Path, name: str
) -> None:
    """A damaged file is not taken for the kernel."""
    installed = host(tmp_path)
    (installed / "sc_neurocore" / LIBRARIES[name]).write_bytes(b"no shared object")
    _assert_absent(installed, interpreter, name)


@pytest.mark.parametrize("name", sorted(LIBRARIES))
def test_the_automatic_choice_takes_the_library_of_the_host(
    interpreter: Path, tmp_path: Path, name: str
) -> None:
    """A host that has one library filters with it."""
    if not (SOURCE_PACKAGE / LIBRARIES[name]).is_file():
        pytest.skip(f"{name}: {LIBRARIES[name]} not built")
    require_processor(name)
    seen = report(host(tmp_path, libraries={name: None}), interpreter, name)
    assert seen["choice"] == name
    assert seen["alone"] == UNLOADED[name]
    assert seen["auto"] == seen["asked"][0] == seen["asked"][1]
    assert len(seen["auto"][0]) == 5


def test_an_engine_without_the_module_of_world_models_filters_too(
    interpreter: Path, tmp_path: Path
) -> None:
    """An engine that is older than that module has the filter at its top."""
    installed = host(tmp_path)
    give_engine(installed, None)
    seen = report(installed, interpreter, "rust")
    assert seen["engine"] == [True, True]
    assert seen["choice"] == "rust"
    assert seen["auto"] == seen["alone"] == seen["asked"][0] == seen["asked"][1]
    assert len(seen["auto"][0]) == 5


def test_an_engine_that_arrives_after_the_import_is_taken(
    interpreter: Path, tmp_path: Path
) -> None:
    """The filter looks for the engine again when it is asked for, as in a notebook."""
    installed = host(tmp_path / "host")
    later = tmp_path / "later"
    later.mkdir()
    give_engine(later, None)
    seen = report(installed, interpreter, "rust", later=later)
    assert seen["engine"] == [False, True]
    assert seen["alone"] == UNLOADED["rust"]
    assert seen["asked"][0] == seen["asked"][1] == seen["auto"]
    assert seen["choice"] == "rust"
    assert len(seen["auto"][0]) == 5


def test_an_engine_that_hands_out_no_function_is_as_good_as_none(
    interpreter: Path, tmp_path: Path
) -> None:
    """What the engine names as its filter must be something that can be called."""
    installed = host(tmp_path)
    give_engine(installed, "def get_lgssm_kalman_filter():\n    return None\n")
    _assert_absent(installed, interpreter, "rust")


def test_python_is_no_native_kernel() -> None:
    """The runner of the kernels does not take the name of the Python path."""
    reference = model()
    observations = reference.Q[:1]
    with pytest.raises(ValueError, match="^filter_native cannot execute the Python backend$"):
        filter_native("python", reference, observations, observations[:, :1])
