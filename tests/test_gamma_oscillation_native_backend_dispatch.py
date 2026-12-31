# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Choice and refusal of the gamma circuit's kernels

"""The gamma circuit finds its compiled kernels, and refuses a named one it cannot load.

The Go and Mojo libraries lie beside the module, so a missing or damaged library is a real file of
a linked installation, and the code runs there in an interpreter of its own.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.network.gamma_oscillation import PINGCircuit
from tests.engine_requirement import require_engine
from tests.studio_linked_installation import REPOSITORY, linked_installation, run_in_installation
from tests.studio_reduced_interpreter import reduced_interpreter

LIBRARIES = {
    "go": "accel/go/gamma_oscillation/libgamma_oscillation.so",
    "mojo": "accel/mojo/kernels/libgamma_oscillation.so",
}
#: Build a circuit with the named kernel, step it, and report the refusal, the log and the spikes.
BUILD = """
import io
import json
import logging
import sys

log = io.StringIO()
logging.basicConfig(stream=log, level=logging.DEBUG)

from sc_neurocore.network.gamma_oscillation import PINGCircuit

refusal, spikes = "", 0
try:
    circuit = PINGCircuit(backend=sys.argv[1])
    spikes = sum(int(circuit.step(dt=0.1)[0].sum()) for _ in range(500))
except RuntimeError as error:
    refusal = str(error)
engine = getattr(sys.modules.get("sc_neurocore_engine"), "__file__", None)
print(json.dumps({"refusal": refusal, "spikes": spikes, "log": log.getvalue(), "engine": engine}))
"""


@pytest.fixture
def installation(tmp_path: Path) -> Path:
    """Lay out the package without the circuit's Go and Mojo libraries.

    Parameters
    ----------
    tmp_path : Path
        Folder of the test.

    Returns
    -------
    Path
        The folder to import the package from.
    """
    return linked_installation(
        tmp_path, real_files=["network/gamma_oscillation.py"], withheld=LIBRARIES.values()
    )


@pytest.mark.parametrize("backend", sorted(LIBRARIES))
def test_a_kernel_that_is_not_built_is_refused(installation: Path, backend: str) -> None:
    """Without its library a named kernel is refused.

    Parameters
    ----------
    installation : Path
        The package without both libraries.
    backend : str
        The kernel the circuit asks for.
    """
    answer = run_in_installation(installation, BUILD, backend)
    assert (
        answer["refusal"] == f"backend='{backend}' requested but {backend} kernel is not available"
    )
    assert "accel unavailable" not in answer["log"]


@pytest.mark.parametrize("backend", sorted(LIBRARIES))
def test_a_damaged_library_is_refused_and_logged(installation: Path, backend: str) -> None:
    """A library that does not load leaves the import working and its kernel refused.

    Parameters
    ----------
    installation : Path
        The package without both libraries.
    backend : str
        The kernel the circuit asks for.
    """
    (installation / "sc_neurocore" / LIBRARIES[backend]).write_bytes(b"not a library")
    answer = run_in_installation(installation, BUILD, backend)
    assert (
        answer["refusal"] == f"backend='{backend}' requested but {backend} kernel is not available"
    )
    assert f"{backend.capitalize()} PING accel unavailable" in answer["log"]


def test_without_the_engine_rust_is_refused_and_auto_takes_python(
    installation: Path, tmp_path: Path
) -> None:
    """The automatic choice falls back to NumPy, the named Rust kernel does not.

    Parameters
    ----------
    installation : Path
        The package without both libraries.
    tmp_path : Path
        Folder of the test, for an interpreter in which the engine is not installed.
    """
    python = reduced_interpreter(tmp_path / "plain", withheld=["sc-neurocore-engine"])
    named = run_in_installation(installation, BUILD, "rust", interpreter=python)
    assert "`sc_neurocore_engine.py_ping_step` is not available" in named["refusal"]
    automatic = run_in_installation(installation, BUILD, "auto", interpreter=python)
    assert automatic["refusal"] == ""
    assert named["engine"] is automatic["engine"] is None
    assert automatic["spikes"] > 0


def test_without_juliacall_the_julia_kernel_is_refused_and_says_why(tmp_path: Path) -> None:
    """An interpreter that has no JuliaCall names the kernel and logs what is missing.

    Parameters
    ----------
    tmp_path : Path
        Folder of the test, for an interpreter in which JuliaCall is not installed.
    """
    python = reduced_interpreter(tmp_path / "plain", withheld=["juliacall"])
    answer = run_in_installation(REPOSITORY / "src", BUILD, "julia", interpreter=python)
    assert answer["refusal"] == "backend='julia' requested but julia kernel is not available"
    assert "Julia PING accel unavailable" in answer["log"]
    assert "No module named 'juliacall'" in answer["log"]


def test_an_engine_built_as_one_module_is_found(installation: Path) -> None:
    """The kernel is also found when the compiled engine is itself the top-level module.

    Parameters
    ----------
    installation : Path
        The package without both libraries.
    """
    compiled = Path(str(require_engine().__file__))
    flat = installation / compiled.name
    flat.symlink_to(compiled)
    answer = run_in_installation(installation, BUILD, "rust")
    assert answer["refusal"] == ""
    assert answer["engine"] == str(flat)
    assert answer["spikes"] == run_in_installation(installation, BUILD, "python")["spikes"] > 0


@pytest.mark.parametrize("backend", ["python", "rust", "go", "mojo"])
def test_a_driven_circuit_gives_boolean_spike_trains(backend: str) -> None:
    """Every kernel returns one boolean per cell, and both populations fire.

    Parameters
    ----------
    backend : str
        The kernel the circuit asks for.

    Raises
    ------
    RuntimeError
        If the NumPy or the Rust kernel is refused; an unbuilt Go or Mojo kernel skips the case.
    """
    if backend == "rust":
        require_engine()
    try:
        ping = PINGCircuit(
            n_excitatory=12,
            n_inhibitory=6,
            i_drive_e_mean=4.0,
            i_drive_e_sigma=0.0,
            i_drive_i_mean=4.0,
            i_drive_i_sigma=0.0,
            sigma_e=0.0,
            sigma_i=0.0,
            seed=17,
            backend=backend,
        )
    except RuntimeError as refusal:
        if backend not in LIBRARIES:
            raise
        pytest.skip(str(refusal))

    fired = np.zeros(2, dtype=np.int64)
    for _ in range(250):
        spikes = ping.step(dt=0.1)
        assert [train.dtype for train in spikes] == [np.dtype(np.bool_)] * 2
        assert [train.shape for train in spikes] == [(12,), (6,)]
        fired += [int(np.count_nonzero(train)) for train in spikes]
    assert np.all(fired > 0)
    assert np.all(np.isfinite(ping.v_e)) and np.all(np.isfinite(ping.v_i))
    assert np.all(ping.g_ampa_e >= 0.0) and np.all(ping.g_gaba_i >= 0.0)
