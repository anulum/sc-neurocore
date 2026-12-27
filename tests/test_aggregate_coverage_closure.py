# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Aggregate coverage edge contracts

"""Close genuine public and foreign-boundary branches in the aggregate gate."""

from __future__ import annotations

import importlib
import json
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest


SPIKE_STATS_MODULE_NAMES = ("correlation", "distance", "information", "variability")


@pytest.mark.parametrize("name", SPIKE_STATS_MODULE_NAMES)
def test_spike_stats_import_detects_real_extension(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Import-time acceleration flags reflect an importable compiled module."""
    module = importlib.import_module(f"sc_neurocore.analysis.spike_stats.{name}")
    extension_name = "sc_neurocore.analysis.spike_stats.spike_stats_core"
    fake = ModuleType(extension_name)
    monkeypatch.setitem(sys.modules, extension_name, fake)
    reloaded = importlib.reload(module)
    assert reloaded._HAS_RUST is True
    monkeypatch.undo()
    importlib.reload(reloaded)


def test_spike_stats_native_dispatch_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """Correlation, distances, and variability pass canonical arrays to Rust."""
    correlation = importlib.import_module("sc_neurocore.analysis.spike_stats.correlation")
    distance = importlib.import_module("sc_neurocore.analysis.spike_stats.distance")
    variability = importlib.import_module("sc_neurocore.analysis.spike_stats.variability")
    fake = SimpleNamespace(
        py_event_synchronization=lambda *_args: 0.25,
        py_victor_purpura_distance=lambda *_args: 1.0,
        py_spike_sync=lambda *_args: 0.5,
        py_lempel_ziv_complexity=lambda *_args: 0.75,
        py_approximate_entropy=lambda *_args: 0.1,
        py_sample_entropy=lambda *_args: 0.2,
        py_permutation_entropy=lambda *_args: 0.3,
    )
    for module in (correlation, distance, variability):
        monkeypatch.setattr(module, "_HAS_RUST", True)
        monkeypatch.setattr(module, "_ssc", fake)
    train = np.asarray([1, 0, 1, 0, 1], dtype=np.int64)
    assert correlation.event_synchronization(train, train) == 0.25
    assert distance.victor_purpura_distance(np.asarray([0.1]), np.asarray([0.2])) == 1.0
    assert distance.spike_sync(np.asarray([0.1]), np.asarray([0.2])) == 0.5
    assert variability.lempel_ziv_complexity(train) == 0.75
    assert variability.approximate_entropy(train) == 0.1
    assert variability.sample_entropy(train) == 0.2
    assert variability.permutation_entropy(train) == 0.3


def test_circt_success_writes_exported_verilog(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """Successful verify/export writes the exact CIRCT stdout artifact."""
    module = importlib.import_module("sc_neurocore.compiler.mlir_emitter")
    responses = iter(
        (
            SimpleNamespace(returncode=0, stdout="", stderr=""),
            SimpleNamespace(returncode=0, stdout="module ok;", stderr=""),
        )
    )
    monkeypatch.setattr(module.subprocess, "run", lambda *_args, **_kwargs: next(responses))
    mlir = tmp_path / "model.mlir"
    verilog = tmp_path / "model.sv"
    mlir.write_text("module", encoding="utf-8")
    module._lower_with_circt("circt-opt", mlir, verilog)
    assert verilog.read_text(encoding="utf-8") == "module ok;"


def test_evolution_native_import_and_distance(monkeypatch: pytest.MonkeyPatch) -> None:
    """Speciation detects and executes the compiled genomic-distance path."""
    module = importlib.import_module("sc_neurocore.evo_substrate.speciation")
    extension_name = "sc_neurocore.evo_substrate.evo_substrate_core"
    fake = ModuleType(extension_name)
    fake.py_genomic_distance = lambda *_args: 0.125
    monkeypatch.setitem(sys.modules, extension_name, fake)
    monkeypatch.setattr(module.importlib, "import_module", lambda _name: fake)
    module = importlib.reload(module)
    genome = SimpleNamespace(to_vector=lambda: np.asarray([1.0]))
    assert module._HAS_RUST_EVO is True
    assert module.genomic_distance(genome, genome) == 0.125


def test_reference_trace_loader_skips_v1_payload_without_model(tmp_path: Any) -> None:
    """A v1-adjacent identity payload without a model remains outside the DSL corpus."""
    module = importlib.import_module("sc_neurocore.neurons.reference_trace_io")
    payload = {"schema_version": module.REFERENCE_TRACE_SCHEMA_VERSION}
    path = tmp_path / "identity.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert module._load_spec_file(path) is None


def test_gotm_brain_import_detects_local_llm_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    """The optional GOTM adapter advertises availability when both symbols exist."""
    module = importlib.import_module("sc_neurocore.quantum_cognition.gotm_brain")
    fake = ModuleType("llm")
    fake.Endpoint = object
    fake.chat = lambda *_args, **_kwargs: "ok"
    monkeypatch.setitem(sys.modules, "llm", fake)
    reloaded = importlib.reload(module)
    assert reloaded.HAS_LLM is True
    monkeypatch.undo()
    importlib.reload(reloaded)
