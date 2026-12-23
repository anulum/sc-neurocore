# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio fallbacks for a missing engine, damaged model descriptors and a directory without sync

"""Reach the Studio paths that a complete installation never takes.

A current engine wheel, readable model descriptors and a filesystem that syncs
directories leave fallbacks unexercised. Each is produced here for real where
that is possible:

* an interpreter whose site-packages hold everything except the engine
  package, as an installation without the optional engine has: the network
  module declares the simulator unavailable, the E-I network runs on NumPy and
  the compiler routes name the missing dependency;
* a package tree whose Python modules are links to the repository's own files,
  so their execution is recorded against them, but whose model descriptor
  directory is a real copy with real damage: an unparsable file, a file the
  process may not read, a file naming another class and one naming another
  module;
* a request with a parameter the model does not have, whose budget still
  charges the model's declared sub-steps.

Two fallbacks are reached through substitutes. Each is justified under
CEO_DIRECTIVES §8 next to its test, with the real tests of the nearest path:
a state layout that cannot be read after the run inputs resolved, and a
directory that refuses to be synced. An engine older than the decimal-clock
declaration is not substituted here: the hosted Studio network step installs
the released engine 4.1.0 and runs the public network on a decimal grid with it
(``tests/test_studio_ei_network_model.py``).
"""

from __future__ import annotations

import errno
import json
import os
import shutil
import stat
import subprocess
import sys
import sysconfig
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.studio import state_layout, workspace_schema
from sc_neurocore.studio.platform import analysis_limits
from sc_neurocore.studio.platform.analysis_limits import (
    ModelCostFactors,
    resolve_model_cost_factors,
)

REPOSITORY = Path(__file__).resolve().parents[1]
PACKAGE = REPOSITORY / "src" / "sc_neurocore"

#: Starts measurement in a child the way the virtual environment's coverage
#: hook does; a child started with ``-S`` does not process that hook.
_MEASURED = (
    "import os\n"
    "if os.getenv('COVERAGE_PROCESS_START') or os.getenv('COVERAGE_PROCESS_CONFIG'):\n"
    "    import coverage\n"
    "    coverage.process_startup()\n"
)


def _child(source: str, path: list[Path], *, without_site: bool) -> dict[str, Any]:
    """Run ``source`` in a fresh interpreter with ``path`` first on its import path.

    With ``without_site`` the interpreter skips site processing, so nothing
    outside ``path`` and the standard library can be imported. The child
    prints one JSON object. It runs in the repository, because coverage names a
    file by its path from the working directory, and leaves that directory out
    of its import path.
    """
    options = ["-P", "-S"] if without_site else ["-P"]
    completed = subprocess.run(
        [sys.executable, *options, "-c", _MEASURED + source],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(str(entry) for entry in path)},
        cwd=REPOSITORY,
        timeout=600,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    result: dict[str, Any] = json.loads(completed.stdout.splitlines()[-1])
    return result


@pytest.fixture(scope="module")
def without_engine(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return a site directory holding every installed distribution except the engine.

    Each entry links to the installed one. The engine package, this
    repository's own installed copy and the start-up hooks are left out; the
    repository's ``src`` is imported instead.
    """
    installed = Path(sysconfig.get_paths()["purelib"])
    assert (installed / "sc_neurocore_engine").exists(), "the engine is installed here"
    site = tmp_path_factory.mktemp("site-without-engine")
    for entry in installed.iterdir():
        name = entry.name
        if (
            name.startswith(("sc_neurocore_engine", "sc_neurocore-", "__editable__"))
            or name == "sc_neurocore"
            or name.endswith(".pth")
        ):
            continue
        (site / name).symlink_to(entry)
    return site


_WITHOUT_ENGINE = """
import importlib.util, json
import sc_neurocore
from sc_neurocore.studio import network
try:
    network.get_ei_network_simulator()
    declared = None
except ImportError as refusal:
    declared = str(refusal)
result = network.simulate_ei_network(n_exc=4, n_inh=2, duration=0.3, dt=0.1)
print(json.dumps({
    "origin": sc_neurocore.__file__,
    "engine": importlib.util.find_spec("sc_neurocore_engine") is not None,
    "declared": declared,
    "populations": [result["n_exc"], result["n_inh"]],
    "lengths": [len(result["rate_time"]), len(result["exc_rates"]), len(result["inh_rates"])],
}))
"""


def test_without_the_engine_package_the_network_runs_on_numpy(without_engine: Path) -> None:
    """An installation without the engine imports the network module and runs it on NumPy.

    The module declares the simulator unavailable, and 0.3 ms at 0.1 ms runs
    its three steps on the NumPy path.
    """
    result = _child(_WITHOUT_ENGINE, [REPOSITORY / "src", without_engine], without_site=True)
    assert result == {
        "origin": str(PACKAGE / "__init__.py"),
        "engine": False,
        "declared": "Studio Rust E-I network simulator unavailable",
        "populations": [4, 2],
        "lengths": [3, 3, 3],
    }


_COMPILER_WITHOUT_ENGINE = """
import importlib.util, json
from sc_neurocore.studio import equation_ir
from sc_neurocore.studio.equation_ir_schema import EquationIRTextRequest

try:
    equation_ir.verify_equation_ir(EquationIRTextRequest(ir_text="graph"))
except equation_ir.EquationIRRefusal as refused:
    answer = [refused.status_code, refused.stage, refused.code, refused.message]
print(json.dumps({
    "origin": equation_ir.__file__,
    "engine": importlib.util.find_spec("sc_neurocore_engine") is not None,
    "refusal": answer,
}))
"""


def test_without_the_engine_package_the_compiler_names_the_missing_dependency(
    without_engine: Path,
) -> None:
    """An installation without the engine cannot read IR text, which is not the caller's fault."""
    result = _child(
        _COMPILER_WITHOUT_ENGINE, [REPOSITORY / "src", without_engine], without_site=True
    )
    assert result == {
        "origin": str(PACKAGE / "studio" / "equation_ir.py"),
        "engine": False,
        "refusal": [
            503,
            "structure",
            "dependency_unavailable",
            "A required compiler dependency is unavailable.",
        ],
    }


def _linked_package(root: Path) -> Path:
    """Build a package tree of links to this repository's modules with real descriptor copies.

    ``model_catalogue.py`` is copied rather than linked because it finds the
    descriptor directory next to its own resolved file; every other module is
    a link, so coverage records its execution against the repository's file.
    """
    target = root / "sc_neurocore"
    for directory, subdirectories, files in os.walk(PACKAGE):
        subdirectories[:] = [name for name in subdirectories if name != "__pycache__"]
        relative = Path(directory).relative_to(PACKAGE)
        (target / relative).mkdir(parents=True, exist_ok=True)
        for name in files:
            source = Path(directory) / name
            copied = relative == Path("neurons", "model_descriptors") or (
                relative == Path("neurons") and name == "model_catalogue.py"
            )
            if copied:
                shutil.copy2(source, target / relative / name)
            else:
                (target / relative / name).symlink_to(source)
    return target / "neurons" / "model_descriptors"


@pytest.fixture(scope="module")
def damaged_descriptors(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """Return a package root whose descriptors are really damaged.

    The Hodgkin-Huxley descriptor is cut off mid-table, the Lapicque descriptor
    may not be read, the AdEx descriptor names another class and the Izhikevich
    2007 descriptor names another module.
    """
    root = tmp_path_factory.mktemp("damaged-package")
    descriptors = _linked_package(root)
    (descriptors / "HodgkinHuxleyNeuron.toml").write_text("[model\nclass_name =\n")
    adex = descriptors / "AdExNeuron.toml"
    text = adex.read_text(encoding="utf-8")
    assert text.count('class_name = "AdExNeuron"') == 1
    adex.write_text(text.replace('class_name = "AdExNeuron"', 'class_name = "AnotherNeuron"'))
    izhikevich = descriptors / "Izhikevich2007Neuron.toml"
    text = izhikevich.read_text(encoding="utf-8")
    assert text.count('module = "izhikevich2007"') == 1
    izhikevich.write_text(text.replace('module = "izhikevich2007"', 'module = "misfiled"'))
    unreadable = descriptors / "LapicqueNeuron.toml"
    unreadable.chmod(0)
    try:
        yield root
    finally:
        unreadable.chmod(stat.S_IRUSR | stat.S_IWUSR)


_DAMAGED = """
import json, sys
import sc_neurocore.neurons.model_catalogue as catalogue
from sc_neurocore.studio.model_run_contract import (
    ModelInputError, resolve_model_run_inputs, validated_model_descriptor,
)
from sc_neurocore.studio.platform.analysis_limits import resolve_model_cost_factors

def refusal(call, *arguments):
    try:
        call(*arguments)
    except ModelInputError as error:
        return [error.to_public_detail(), type(error.__cause__).__name__]
    return None

hodgkin = resolve_model_cost_factors("HodgkinHuxleyNeuron", None)
print(json.dumps({
    "descriptors": str(catalogue.DESCRIPTOR_DIR),
    "inputs": refusal(resolve_model_run_inputs, "HodgkinHuxleyNeuron", None, None),
    "unparsable": refusal(validated_model_descriptor, "HodgkinHuxleyNeuron"),
    "unreadable": refusal(validated_model_descriptor, "LapicqueNeuron"),
    "another_class": refusal(validated_model_descriptor, "AdExNeuron"),
    "another_module": refusal(validated_model_descriptor, "Izhikevich2007Neuron"),
    "intact": refusal(validated_model_descriptor, "IzhikevichNeuron"),
    "cost": [hodgkin.dt, hodgkin.substeps, hodgkin.state_count],
}))
"""


def _detail(model: str, reason: str) -> dict[str, str]:
    """Return the public refusal of a model's descriptor."""
    return {"error": "invalid_model_input", "model": model, "field": "name", "reason": reason}


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="a process with root privileges reads a file whatever its permission bits",
)
def test_damaged_descriptors_never_decide_a_run(damaged_descriptors: Path) -> None:
    """Unparsable, unreadable and misfiled descriptors are refused by name; an intact one is used.

    A model whose descriptor cannot be read is still charged on the request's
    default clock, with one sub-step and one state.
    """
    result = _child(_DAMAGED, [damaged_descriptors], without_site=False)
    invalid = _detail("HodgkinHuxleyNeuron", "invalid model descriptor")
    assert result == {
        "descriptors": str(damaged_descriptors / "sc_neurocore" / "neurons" / "model_descriptors"),
        "inputs": [invalid, "TOMLDecodeError"],
        "unparsable": [invalid, "TOMLDecodeError"],
        "unreadable": [_detail("LapicqueNeuron", "invalid model descriptor"), "PermissionError"],
        "another_class": [
            _detail("AdExNeuron", "model descriptor identity mismatch"),
            "NoneType",
        ],
        "another_module": [
            _detail("Izhikevich2007Neuron", "model descriptor identity mismatch"),
            "NoneType",
        ],
        "intact": None,
        "cost": [analysis_limits.resolve_request_timestep(None), 1, 1],
    }


def test_cost_factors_are_reported_without_paths() -> None:
    """The public form carries the four numbers and nothing else."""
    factors = ModelCostFactors(dt=0.5, substeps=4, state_count=3)
    assert factors.to_public_dict() == {
        "dt": 0.5,
        "state_count": 3,
        "substeps": 4,
        "work_per_step": 12,
    }


def test_a_request_the_model_refuses_is_still_charged_for_its_macro_step() -> None:
    """A parameter the model does not have refuses the run but not the budget's macro step.

    Hodgkin-Huxley declares a 1 ms macro step of 0.01 ms sub-steps, so the
    budget charges 100 sub-steps of its four declared states. A requested step
    other than the declared sub-step is refused by the run itself, and the
    projection then falls back to the requested step.
    """
    unknown = {"no_such_parameter": 1.0}
    declared = resolve_model_cost_factors("HodgkinHuxleyNeuron", None, params=unknown)
    assert (declared.dt, declared.substeps, declared.state_count) == (1.0, 100, 4)
    other = resolve_model_cost_factors("HodgkinHuxleyNeuron", 0.5, params=unknown)
    assert (other.dt, other.substeps, other.state_count) == (0.5, 1, 1)
    assert analysis_limits.resolve_request_timestep(0.5) == 0.5


def test_a_state_layout_that_cannot_be_read_is_charged_as_one_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model whose declared state cannot be read is budgeted with one state.

    Substitute justified under CEO_DIRECTIVES §8. ``declared_state`` reads the
    same descriptor and schema identity that the run inputs and the macro step
    read first, so every real failure of it (an unparsable, unreadable or
    misfiled descriptor) has already returned the default budget before the
    state count is asked for; over all 185 registered models, none whose inputs
    resolve has an unreadable state layout. The budget's guard keeps a future
    layout failure from turning a request error into a budget error, so only
    ``declared_state`` is replaced and the macro step is resolved for real, by a
    request with a parameter Hodgkin-Huxley does not have. The real tests of
    the nearest paths are ``test_a_request_the_model_refuses_is_still_charged_for_its_macro_step``
    and ``test_damaged_descriptors_never_decide_a_run`` above.
    """

    def unreadable(_name: str) -> None:
        raise ValueError("state layout is unreadable")

    monkeypatch.setattr(state_layout, "declared_state", unreadable)
    factors = resolve_model_cost_factors(
        "HodgkinHuxleyNeuron", None, params={"no_such_parameter": 1.0}
    )
    assert (factors.dt, factors.substeps, factors.state_count) == (1.0, 100, 1)


@pytest.mark.parametrize("code", [errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP])
def test_a_directory_that_cannot_be_synced_keeps_the_written_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    """Filesystems without directory sync still receive the complete file.

    Substitute justified under CEO_DIRECTIVES §8. A filesystem that refuses to
    sync a directory (FUSE and several network filesystems answer EINVAL,
    ENOSYS or EOPNOTSUPP) cannot be mounted without root privileges, and an
    error returned from a held system call would be injected rather than real.
    ``os.fsync`` is replaced for directory descriptors only; the file's own sync
    and every other system call are real. The real tests of the nearest path
    are the atomic writes of every workspace save in
    ``tests/test_studio_workspace_revisions.py``, whose directory sync succeeds.
    """
    target = tmp_path / "workspace.json"
    real_fsync = os.fsync
    directories: list[int] = []

    def fsync(descriptor: int) -> None:
        if stat.S_ISDIR(os.fstat(descriptor).st_mode):
            directories.append(descriptor)
            raise OSError(code, os.strerror(code))
        real_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", fsync)
    workspace_schema.write_atomic(target, "{}\n")
    assert target.read_text(encoding="utf-8") == "{}\n"
    assert len(directories) == 1
    assert [path.name for path in tmp_path.iterdir()] == ["workspace.json"]


def test_another_directory_sync_failure_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An input/output error while syncing the directory reaches the caller.

    Substitute justified under CEO_DIRECTIVES §8. A device that fails a
    directory sync with EIO cannot be produced without root privileges to
    attach a failing block device, and an error returned from a held system
    call would be injected rather than real. ``os.fsync`` is replaced for
    directory descriptors only. The real tests of the nearest path are the
    atomic writes of every workspace save in
    ``tests/test_studio_workspace_revisions.py``, whose directory sync succeeds.
    """
    target = tmp_path / "workspace.json"
    real_fsync = os.fsync

    def fsync(descriptor: int) -> None:
        if stat.S_ISDIR(os.fstat(descriptor).st_mode):
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        real_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", fsync)
    with pytest.raises(OSError, match=os.strerror(errno.EIO)):
        workspace_schema.write_atomic(target, "{}\n")
    assert target.read_text(encoding="utf-8") == "{}\n"
