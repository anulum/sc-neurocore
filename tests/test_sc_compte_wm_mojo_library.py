# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the Mojo library of the working-memory network, from absent to built
"""Run the working-memory network on a host without its Mojo library, then with several in turn."""

from __future__ import annotations

import shutil
from typing import Any

import pytest
from numpy.random import mtrand

from sc_neurocore.accel.mojo.native_library import refusal_for_host
from tests.bare_host import BareHost, bare_host
from tests.model_lane_reports import other_source, without_library_afterwards
from tools.build_accel_backends import build_target, discover_targets

_KERNEL = "sc_compte_wm_network"
_REPORT = """
import json
from sc_neurocore.accel.mojo.sc_compte_wm_network import SCCompteWMMojoNetwork
from sc_neurocore.network import (
    SCCompteWMStimulus, run_sc_compte_wm_network, sc_compte_wm_backend_status
)

report = {"status": {}, "runs": {}, "refusals": {}}
for entry in sc_compte_wm_backend_status():
    report["status"][entry.backend] = [entry.available, entry.reason]
cue = SCCompteWMStimulus(0.0, 0.1, 600_000.0, center_deg=90.0)
for backend in ("python", "mojo"):
    try:
        receipt = run_sc_compte_wm_network(
            0.1, backend=backend, stimuli=(cue,), statistics_window_ms=0.1
        ).receipt
        report["runs"][backend] = [
            receipt.steps, receipt.excitatory_spikes, receipt.input_sha256, receipt.spike_sha256
        ]
    except RuntimeError as error:
        report["refusals"][backend] = [type(error).__name__, str(error)]
try:
    network = SCCompteWMMojoNetwork()
except RuntimeError as error:
    cause = error.__cause__
    report["refusals"]["network"] = [type(error).__name__, str(error)]
    report["cause"] = None if cause is None else [isinstance(cause, OSError), str(cause)]
else:
    before = network.state().sha256()
    try:
        network.step()
    except RuntimeError as error:
        report["refusals"]["step"] = [type(error).__name__, str(error)]
    report["moved"] = network.state().sha256() != before
print(json.dumps(report))
"""


@pytest.fixture(scope="module")
def host(tmp_path_factory: pytest.TempPathFactory) -> BareHost:
    """Lay out a host without the engine, juliacall and the library of the network."""
    return bare_host(tmp_path_factory.mktemp("bare"), _KERNEL)


@pytest.fixture(scope="module")
def absent(host: BareHost) -> dict[str, Any]:
    """Ask the host before it has the library."""
    return host.run(_REPORT)


def _build_as_the_tool_does(host: BareHost) -> None:
    """Let the build tool find and build the library of the wrapper, or skip without mojo."""
    if shutil.which("mojo") is None:
        pytest.skip("the mojo command is not installed")
    folder = host.source / "sc_neurocore/accel/mojo" / _KERNEL
    targets = discover_targets("mojo", accel_root=host.source / "sc_neurocore/accel")
    found = [target for target in targets if target.source == folder / f"{_KERNEL}.mojo"]
    assert [target.output for target in found] == [folder / f"lib{_KERNEL}.so"]
    result = build_target(found[0])
    assert result.ok, result.detail


def _refused_unread() -> bool:
    """Tell whether this processor is refused every Mojo library before the file is opened."""
    return refusal_for_host() is not None


def test_a_host_without_the_library_names_the_command(
    host: BareHost, absent: dict[str, Any]
) -> None:
    """The status, the dispatcher and the network give one reason, and Python computes."""
    available, reason = absent["status"]["mojo"]
    assert available is False
    host.expect_the_command("mojo", reason)
    assert absent["refusals"] == {
        "mojo": ["SCCompteWMBackendUnavailable", reason],
        "network": ["RuntimeError", reason],
    }
    assert absent["cause"] is None
    assert absent["status"]["python"] == [True, None]
    assert absent["runs"]["python"][0] == 5
    assert absent["runs"]["python"][1] > 0


def test_a_file_that_does_not_fit_is_an_absent_lane(host: BareHost) -> None:
    """A damaged file and a foreign library state what is wrong, with the error of the loader."""
    with without_library_afterwards(host, "mojo") as library:
        library.write_bytes(b"not a shared library")
        damaged = host.run(_REPORT)
        shutil.copy2(str(mtrand.__file__), library)
        foreign = host.run(_REPORT)
    unloadable = "cannot be loaded on this host"
    unknown = unloadable if _refused_unread() else "was built from other sources"
    for report, reason, from_loader in (
        (damaged, unloadable, True),
        (foreign, unknown, _refused_unread()),
    ):
        available, text = report["status"]["mojo"]
        assert available is False
        assert text.startswith(f"{library.name} {reason}. Run: cd {library.parent} && mojo build ")
        assert report["refusals"]["mojo"] == ["SCCompteWMBackendUnavailable", text]
        assert report["refusals"]["network"] == ["RuntimeError", text]
        assert report["cause"][0] is from_loader
        assert str(library) in report["cause"][1]
        assert list(report["runs"]) == ["python"]


def test_the_named_command_builds_the_lane(host: BareHost, absent: dict[str, Any]) -> None:
    """After the command of the refusal, five steps give the input and the spikes of Python."""
    with without_library_afterwards(host, "mojo"):
        host.build("mojo", absent["status"]["mojo"][1])
        report = host.run(_REPORT)
    assert report["status"]["mojo"] == [True, None]
    assert report["refusals"] == {}
    assert report["moved"] is True
    assert report["runs"]["mojo"] == report["runs"]["python"] == absent["runs"]["python"]


@pytest.mark.parametrize(
    ("written", "instead", "refused", "text"),
    [
        pytest.param(
            "or j_minus <= 0.0:",
            "or j_minus > 0.0:",
            "network",
            "Mojo footprint construction failed with status 2",
            id="footprint",
        ),
        pytest.param(
            "if mean > 32.0:",
            "if mean < 32.0:",
            "step",
            "Mojo counter-Poisson sampling failed with status 1",
            id="counter",
        ),
    ],
)
def test_a_status_of_the_library_ends_the_run(
    host: BareHost, written: str, instead: str, refused: str, text: str
) -> None:
    """A footprint or counter function that refuses its arguments gives no result and no state."""
    with without_library_afterwards(host, "mojo"):
        with other_source(host, "mojo", written, instead):
            _build_as_the_tool_does(host)
        report = host.run(_REPORT)
    assert report["status"]["mojo"] == [True, None]
    assert report["refusals"] == {
        "mojo": ["RuntimeError", text],
        refused: ["RuntimeError", text],
    }
    assert report.get("moved", False) is False


def test_a_library_without_one_of_the_functions_is_an_absent_lane(host: BareHost) -> None:
    """A library in which the step has another name has the other two functions and is not used."""
    step = f"{_KERNEL}_step_c"
    with without_library_afterwards(host, "mojo") as library:
        with other_source(host, "mojo", step, f"{_KERNEL}_advance_c"):
            _build_as_the_tool_does(host)
        report = host.run(_REPORT)
    available, reason = report["status"]["mojo"]
    assert available is False
    expected = (
        "cannot be loaded on this host" if _refused_unread() else "was built from other sources"
    )
    assert reason.startswith(f"{library.name} {expected}. Run: ")
    if not _refused_unread():
        assert step in report["cause"][1]
