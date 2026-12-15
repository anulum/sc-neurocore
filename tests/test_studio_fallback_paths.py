# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio fallbacks for an older engine, an unreadable model and a directory without sync

"""Reach the Studio paths that a complete installation never takes.

A current engine wheel, readable model files and a filesystem that syncs
directories leave three fallbacks unexercised: the NumPy balanced network,
the analysis cost of a model whose inputs cannot be resolved, and the
tolerated directory sync refusal of an atomic workspace write. Each case
below removes exactly one of those conditions. The last cases give the
model contract a descriptor that cannot be read or that names another
model, which a shipped catalogue never does.
"""

from __future__ import annotations

import errno
import importlib
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from sc_neurocore.neurons.model_registry import MODEL_MODULES
from sc_neurocore.studio import model_run_contract, network, state_layout, workspace_schema
from sc_neurocore.studio.model_run_contract import ModelInputError
from sc_neurocore.studio.platform import analysis_limits
from sc_neurocore.studio.platform.analysis_limits import (
    ModelCostFactors,
    resolve_model_cost_factors,
)


def test_a_missing_engine_simulator_runs_the_numpy_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the Rust simulator the same request completes on the NumPy path."""

    def unavailable() -> None:
        raise ImportError("Studio Rust E-I network simulator unavailable")

    monkeypatch.setattr(network, "get_ei_network_simulator", unavailable)
    result = network.simulate_ei_network(n_exc=4, n_inh=2, duration=0.3, dt=0.1)
    assert result["n_exc"] == 4 and result["n_inh"] == 2
    assert len(result["rate_time"]) == len(result["exc_rates"]) == len(result["inh_rates"])


def test_an_engine_on_the_binary_clock_is_not_used_for_a_decimal_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """0.3 ms at 0.1 ms is three steps; an engine that would run two is passed over."""
    calls: list[dict[str, object]] = []

    def simulate(**arguments: object) -> dict[str, object]:
        calls.append(arguments)
        return {}

    monkeypatch.setattr(network, "get_ei_network_simulator", lambda: simulate)
    monkeypatch.setattr(
        network, "import_module", lambda _name: SimpleNamespace(EI_NETWORK_DECIMAL_CLOCK=False)
    )
    assert int(0.3 / 0.1) == 2
    result = network.simulate_ei_network(n_exc=4, n_inh=2, duration=0.3, dt=0.1)
    assert calls == []
    assert result["n_exc"] == 4 and result["duration"] == 0.3


def test_the_module_declares_an_unavailable_simulator_without_the_engine_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Importing the network module without the engine's Studio package still succeeds."""
    monkeypatch.setitem(sys.modules, "sc_neurocore_engine.studio", None)
    try:
        reloaded = importlib.reload(network)
        with pytest.raises(ImportError, match="simulator unavailable"):
            reloaded.get_ei_network_simulator()
    finally:
        monkeypatch.undo()
        importlib.reload(network)


def test_cost_factors_are_reported_without_paths() -> None:
    """The public form carries the four numbers and nothing else."""
    factors = ModelCostFactors(dt=0.5, substeps=4, state_count=3)
    assert factors.to_public_dict() == {
        "dt": 0.5,
        "state_count": 3,
        "substeps": 4,
        "work_per_step": 12,
    }


def test_an_unreadable_model_is_still_charged_for_its_macro_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model whose descriptor cannot be read keeps its declared clock in the budget."""

    def unreadable(_name: str) -> None:
        raise ValueError("descriptor is not valid TOML")

    monkeypatch.setattr(model_run_contract, "load_descriptor", unreadable)
    with pytest.raises(ModelInputError, match="invalid model descriptor"):
        model_run_contract.resolve_model_run_inputs("HodgkinHuxleyNeuron", None, None)

    def no_layout(_name: str) -> None:
        raise ValueError("state layout is unreadable")

    monkeypatch.setattr(state_layout, "declared_state", no_layout)
    factors = resolve_model_cost_factors("HodgkinHuxleyNeuron", None)
    assert (factors.dt, factors.substeps, factors.state_count) == (1.0, 100, 1)
    # A step other than the declared sub-step is refused by the run itself; the
    # projection then falls back to the requested step.
    other = resolve_model_cost_factors("HodgkinHuxleyNeuron", 0.5)
    assert (other.dt, other.substeps, other.state_count) == (0.5, 1, 1)
    assert analysis_limits.resolve_request_timestep(0.5) == 0.5


@pytest.mark.parametrize("code", [errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP])
def test_a_directory_that_cannot_be_synced_keeps_the_written_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    """Filesystems without directory sync still receive the complete file."""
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
    """An input/output error while syncing the directory reaches the caller."""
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


def test_an_unreadable_model_descriptor_is_refused_by_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A descriptor file that cannot be read never decides a run's controls."""

    def unreadable(name: str) -> None:
        raise OSError(f"cannot read the descriptor of {name}")

    monkeypatch.setattr(model_run_contract, "load_descriptor", unreadable)
    with pytest.raises(ModelInputError) as refusal:
        model_run_contract.validated_model_descriptor("LapicqueNeuron")
    assert refusal.value.to_public_detail() == {
        "error": "invalid_model_input",
        "model": "LapicqueNeuron",
        "field": "name",
        "reason": "invalid model descriptor",
    }


@pytest.mark.parametrize(
    ("class_name", "module"),
    [("AnotherNeuron", None), ("LapicqueNeuron", "sc_neurocore.neurons.models.misfiled")],
    ids=["class", "module"],
)
def test_a_descriptor_of_another_model_is_refused(
    monkeypatch: pytest.MonkeyPatch, class_name: str, module: str | None
) -> None:
    """A descriptor naming another class or module is refused before it is used."""
    registered = MODEL_MODULES["LapicqueNeuron"]
    misfiled = SimpleNamespace(class_name=class_name, module=module or registered)
    monkeypatch.setattr(model_run_contract, "load_descriptor", lambda name: misfiled)
    with pytest.raises(ModelInputError) as refusal:
        model_run_contract.validated_model_descriptor("LapicqueNeuron")
    assert refusal.value.reason == "model descriptor identity mismatch"
