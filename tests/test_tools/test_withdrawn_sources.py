# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Contracts of the register of withdrawn native sources

"""Hold the register of withdrawn native sources to its decisions and its form."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.withdrawn_sources import REGISTER, WithdrawnSourceError, withdrawn_sources

ROOT = Path(__file__).resolve().parents[2]
_GO_SERVICES = "src/sc_neurocore/accel/go/services"
#: Folders below them whose source of the same name held nothing but empty functions.
_EMPTY_GO_SERVICES = [
    "adaptive_loop",
    "aer_router",
    "analog_bridge",
    "analyzer",
    "app",
    "bci",
    "bci_studio",
    "bitstreams",
    "ccw_bridge",
    "checkpoint",
    "chip_spec",
    "cli",
    "compiler_export",
    "configs",
    "decoder",
    "delay_linear",
    "demonstration_convergence",
    "diagnose",
    "diagnostics",
    "director",
    "dvs",
    "engine",
    "estimator",
    "evs_engine",
    "federated_sc",
    "hypervisor",
    "l15_meta",
    "l16_meta",
    "l7_symbolic",
    "l7_symbolic_coupling",
    "loaders",
    "logging",
    "meta_plasticity",
    "metrics",
    "mlir_emitter",
    "monitor",
    "mpi_runner",
    "network",
    "neuroml",
    "node_map",
    "onnx_export",
    "onnx_exporter",
    "orchestrator",
    "parser",
    "photonic_noc",
    "pipeline",
    "plots",
    "progress",
    "project",
    "projection",
    "psn",
    "quantization",
    "registry",
    "safety_monitor",
    "sc_runtime",
    "server",
    "simulator",
    "sleep_stage_detector",
    "snn_modules",
    "spatial_generative_demo",
    "spike_predictor",
    "streaming_codec",
    "substrate",
    "svg_export",
    "synthesis",
    "tcbo_demo_engine",
    "telemetry",
    "three_d_gen",
    "training",
    "twinsync",
    "utils",
    "uvm_gen",
    "verify_hardware_link",
    "web_viz",
]
_ENTRY = (
    '[[source]]\npath = "native/old.go"\ndecided = "2026-12-31"\nreason = "It returned nothing."\n'
)


def _register(root: Path, text: str) -> Path:
    """Write a register below an empty repository."""
    (root / "tools").mkdir()
    (root / REGISTER).write_text(text, encoding="utf-8")
    return root


def test_the_repository_withdrew_exactly_what_its_owner_decided() -> None:
    """Another entry needs another decision of the project owner, and then a change here."""
    assert withdrawn_sources(ROOT, ".go") == {
        f"{_GO_SERVICES}/{name}/{name}.go" for name in ("real_world", *_EMPTY_GO_SERVICES)
    }
    assert withdrawn_sources(ROOT, ".rs") == {"src/sc_neurocore/accel/rust/safety/real_world.rs"}


def test_a_repository_without_a_register_withdrew_nothing(tmp_path: Path) -> None:
    """An absent register gives no permission."""
    assert withdrawn_sources(tmp_path, ".go") == frozenset()


def test_each_language_sees_its_own_sources(tmp_path: Path) -> None:
    """The suffix decides which check admits the removal."""
    root = _register(tmp_path, _ENTRY + _ENTRY.replace("old.go", "old.rs"))
    assert withdrawn_sources(root, ".go") == {"native/old.go"}
    assert withdrawn_sources(root, ".rs") == {"native/old.rs"}


def test_a_source_that_is_still_there_is_not_withdrawn(tmp_path: Path) -> None:
    """An entry cannot hide the undocumented items of a file that is still built."""
    root = _register(tmp_path, _ENTRY)
    (root / "native").mkdir()
    (root / "native/old.go").write_text("package native\n", encoding="utf-8")
    with pytest.raises(WithdrawnSourceError, match=r"native/old\.go, which is still there"):
        withdrawn_sources(root, ".rs")


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("[[source]\n", "cannot be read"),
        ("", "entries and nothing else"),
        ("source = 1\n", "entries and nothing else"),
        ("other = 1\n" + _ENTRY, "entries and nothing else"),
        (_ENTRY + _ENTRY, "names native/old.go twice"),
        ("source = [1]\n", "needs path, decided and reason"),
        (_ENTRY.replace("reason", "note"), "needs path, decided and reason"),
        (_ENTRY.replace('"2026-12-31"', "2026-12-31"), "are texts"),
        (_ENTRY.replace("native/", "/native/"), "plain path of a file"),
        (_ENTRY.replace("native/", "../native/"), "plain path of a file"),
        (_ENTRY.replace("native/", "./native/"), "plain path of a file"),
        (_ENTRY.replace("native/old.go", "native"), "plain path of a file"),
        (_ENTRY.replace("2026-12-31", "soon"), "no date of the decision"),
        (_ENTRY.replace("It returned nothing.", " "), "has no reason"),
    ],
)
def test_a_damaged_register_is_refused(tmp_path: Path, text: str, reason: str) -> None:
    """A register that cannot be read in full permits nothing."""
    root = _register(tmp_path, text)
    with pytest.raises(WithdrawnSourceError, match=reason):
        withdrawn_sources(root, ".go")
