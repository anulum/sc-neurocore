# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (rust_mpi_workspace) from former test_network_execution_paths.py

"""Network execution paths: the release profile and the Rust result decode."""

from __future__ import annotations

import pytest
from pathlib import (
    Path,
)
from sc_neurocore.network.monitor import (
    SpikeMonitor,
)
from sc_neurocore.network.network import (
    Network,
)
from sc_neurocore.network.population import (
    Population,
)
from tests.network_execution_paths_support import (
    _install_fake_rust_engine,
    _load_toml,
    _MODEL,
)


def test_workspace_release_profile_unwinds_on_panic() -> None:
    """The workspace release profile unwinds on a panic, so Python gets an exception; the engine declares none."""
    project_root = Path(__file__).resolve().parents[1]
    manifest = _load_toml(project_root / "Cargo.toml")
    profile = manifest.get("profile")
    assert isinstance(profile, dict)
    release = profile.get("release")
    assert isinstance(release, dict)
    assert release["panic"] == "unwind"
    assert "overflow-checks" not in release

    engine_manifest = _load_toml(project_root / "engine" / "Cargo.toml")
    assert "profile" not in engine_manifest


def test_run_rust_decodes_voltages_and_spike_events(monkeypatch: pytest.MonkeyPatch) -> None:
    """The packed events of a (fake) runner are decoded into the spike monitor."""
    pop = Population(_MODEL, 3)
    monitor = SpikeMonitor(pop)
    net = Network(pop, monitor)
    _install_fake_rust_engine(monkeypatch)
    net.run(0.005, dt=0.001, backend="rust")
    # The crafted spike event (neuron 1 at step 2) is decoded into the monitor.
    assert 1 in monitor._neuron_ids
    assert 2 in monitor._timesteps
