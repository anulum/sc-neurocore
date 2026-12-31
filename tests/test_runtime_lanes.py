# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Execution-lane distribution contract tests

"""A lane is reported present only when this installation holds its resources."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from sc_neurocore.runtime_lanes import (
    ACCEL_ROOT,
    CONTRACT,
    WHEEL_JULIA_SUBSETS,
    LaneStatus,
    lane_statuses,
)
from tests.cli_test_support import run_cli
from tests.engine_requirement import require_engine
from tests.studio_linked_installation import REPOSITORY, run_in_installation

_BLOCKED_ENGINE = """
import json, sys
from pathlib import Path
from sc_neurocore.runtime_lanes import lane_statuses
sys.modules["sc_neurocore_engine"] = None
rust = next(s for s in lane_statuses(accel_root=Path(sys.argv[1])) if s.lane == "rust")
print(json.dumps({"present": rust.resources_present, "detail": rust.detail}))
"""


def _by_lane(statuses: tuple[LaneStatus, ...]) -> dict[str, LaneStatus]:
    return {status.lane: status for status in statuses}


def _installed(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def test_the_contract_names_every_lane_once_with_its_distribution() -> None:
    """Julia ships selected sources; Rust needs a package and Go/Mojo need builds."""
    assert [(contract.lane, contract.distribution) for contract in CONTRACT] == [
        ("python", "bundled"),
        ("rust", "optional-package"),
        ("julia", "bundled-source"),
        ("go", "source-checkout"),
        ("mojo", "source-checkout"),
    ]
    assert all(contract.requirement for contract in CONTRACT)


def test_an_installation_without_native_resources_reports_what_is_missing(
    tmp_path: Path,
) -> None:
    """With no kernel sources or libraries, only Python and an installed engine remain."""
    statuses = _by_lane(lane_statuses(accel_root=tmp_path))

    assert statuses["python"].resources_present
    assert statuses["rust"] == _by_lane(lane_statuses())["rust"]
    for lane in ("julia", "go", "mojo"):
        status = statuses[lane]
        assert not status.resources_present
        assert "source checkout" in status.detail
    assert "Julia kernel sources" in statuses["julia"].detail
    assert "No built Go shared libraries" in statuses["go"].detail
    assert "No built Mojo shared libraries" in statuses["mojo"].detail


def test_native_resources_count_only_where_the_lane_keeps_them(tmp_path: Path) -> None:
    """Kernel sources and built libraries are found in their own lane directories."""
    (tmp_path / "julia" / "neurons").mkdir(parents=True)
    (tmp_path / "julia" / "neurons" / "kernel.jl").write_text("# kernel\n", encoding="utf-8")
    (tmp_path / "go" / "alpha").mkdir(parents=True)
    (tmp_path / "go" / "alpha" / "libalpha.so").write_bytes(b"\x7fELF")
    # A Mojo library filed under the Go lane is not a Mojo library.
    (tmp_path / "mojo").mkdir()
    (tmp_path / "mojo" / "libalpha.so").mkdir()

    statuses = _by_lane(lane_statuses(accel_root=tmp_path))

    assert statuses["julia"].resources_present == _installed("juliacall")
    assert statuses["go"].resources_present
    assert statuses["go"].detail == "Built Go shared libraries are present."
    assert not statuses["mojo"].resources_present


@pytest.mark.parametrize("model_kernel", [None, "kernel.jl", "neurons/kernel.jl"])
def test_wheel_conversion_and_dataset_julia_sources_are_not_model_kernels(
    tmp_path: Path, model_kernel: str | None
) -> None:
    """The wheel's own IF and dataset Julia sources never make the model-kernel lane present."""
    for subset in WHEEL_JULIA_SUBSETS:
        (tmp_path / "julia" / subset).mkdir(parents=True)
        (tmp_path / "julia" / subset / f"{subset}.jl").write_text("# owned\n", encoding="utf-8")
    if model_kernel is not None:
        (tmp_path / "julia" / model_kernel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "julia" / model_kernel).write_text("# kernel\n", encoding="utf-8")

    julia = _by_lane(lane_statuses(accel_root=tmp_path))["julia"]

    assert julia.resources_present == (model_kernel is not None and _installed("juliacall"))
    if model_kernel is None:
        assert "Julia kernel sources" in julia.detail
        assert "Conversion and dataset sources alone do not provide a model kernel" in julia.detail


def test_this_checkout_reports_the_resources_it_holds() -> None:
    """The default root is the installed accel package, read as files."""
    statuses = _by_lane(lane_statuses())

    assert ACCEL_ROOT.name == "accel" and ACCEL_ROOT.is_dir()
    model_kernels = [
        path
        for path in (ACCEL_ROOT / "julia").rglob("*.jl")
        if path.relative_to(ACCEL_ROOT / "julia").parts[0] not in WHEEL_JULIA_SUBSETS
    ]
    assert statuses["julia"].resources_present == (bool(model_kernels) and _installed("juliacall"))
    assert statuses["go"].resources_present == any((ACCEL_ROOT / "go").rglob("*.so"))
    assert statuses["mojo"].resources_present == any((ACCEL_ROOT / "mojo").rglob("*.so"))


def test_an_engine_that_a_process_blocks_is_absent(tmp_path: Path) -> None:
    """``None`` in ``sys.modules`` is Python's own way to keep a module from being imported."""
    answer = run_in_installation(REPOSITORY / "src", _BLOCKED_ENGINE, str(tmp_path))
    assert answer["present"] is False
    assert answer["detail"].startswith("The sc_neurocore_engine package is not installed.")


def test_an_engine_that_this_process_uses_is_present(tmp_path: Path) -> None:
    """The loaded module answers, wherever it was found."""
    require_engine()
    rust = _by_lane(lane_statuses(accel_root=tmp_path))["rust"]
    assert (rust.resources_present, rust.detail) == (
        True,
        "The sc_neurocore_engine package is installed.",
    )


def test_info_prints_every_lane_as_the_contract_reports_it(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The installed-runtime report carries each lane's state and requirement."""
    assert run_cli("info") == 0
    out = capsys.readouterr().out
    assert "Execution lanes:" in out
    for status in lane_statuses():
        state = "present" if status.resources_present else "absent"
        assert f"  {status.lane} ({status.distribution}): {state}. {status.detail}" in out
