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
