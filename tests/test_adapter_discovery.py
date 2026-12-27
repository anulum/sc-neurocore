# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the discovery of adapter classes

"""Adapter classes of this package and of installed packages, found and registered by name."""

from __future__ import annotations

import importlib
import sys
import tomllib
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from textwrap import dedent

import numpy as np
import pytest

import sc_neurocore.adapters
from sc_neurocore.adapters import holonomic
from sc_neurocore.adapters.base import BaseStochasticAdapter
from sc_neurocore.adapters.holonomic import create_adapter
from sc_neurocore.adapters.importers import NeuroMLImporter, SONATAImporter, SpikeInterfaceImporter
from sc_neurocore.utils.adapter_discovery import (
    ADAPTER_ENTRY_POINT_GROUP,
    FIRST_PARTY_ADAPTERS,
    discover_adapters,
)
from sc_neurocore.utils.registry import registry

_ROOT = Path(__file__).resolve().parents[1]
_Install = Callable[[str, str, str], None]


@pytest.fixture
def install(tmp_path: Path) -> Iterator[_Install]:
    """Give a function that installs a package with one adapter; afterwards all of them are gone."""
    modules = set(sys.modules)

    def package(name: str, entry: str, code: str) -> None:
        """Write the module and the metadata that a wheel of the package would unpack."""
        (tmp_path / f"{name}.py").write_text(dedent(code), encoding="utf-8")
        metadata = tmp_path / f"{name}-1.0.dist-info"
        metadata.mkdir()
        (metadata / "METADATA").write_text(
            f"Metadata-Version: 2.4\nName: {name}\nVersion: 1.0\n", encoding="utf-8"
        )
        (metadata / "entry_points.txt").write_text(
            f"[{ADAPTER_ENTRY_POINT_GROUP}]\n{entry}\n", encoding="utf-8"
        )
        importlib.invalidate_caches()

    sys.path.append(str(tmp_path))
    try:
        yield package
    finally:
        sys.path.remove(str(tmp_path))
        for name in set(sys.modules) - modules:
            if getattr(sys.modules[name], "__file__", None) == str(tmp_path / f"{name}.py"):
                del sys.modules[name]
        registry.clear("adapter")
        importlib.reload(holonomic)


def test_the_package_declares_its_adapters_as_entry_points() -> None:
    """The table in the module and the one in pyproject.toml are the same."""
    project = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["entry-points"][ADAPTER_ENTRY_POINT_GROUP] == FIRST_PARTY_ADAPTERS


def test_a_source_checkout_finds_its_own_adapters() -> None:
    """Without entry points; the registry then holds them beside the sixteen layers."""
    found = discover_adapters(include_entry_points=False)
    assert found.keys() == FIRST_PARTY_ADAPTERS.keys()
    for name, adapter in found.items():
        assert f"{adapter.__module__}:{adapter.__name__}" == FIRST_PARTY_ADAPTERS[name]
        assert registry.get("adapter", name) is adapter
    layers = {type(create_adapter(layer)) for layer in range(1, 17)}
    named = {registry.get("adapter", name) for name in registry.list("adapter")}
    assert len(layers) == 16
    assert named >= layers | set(found.values())
    assert sc_neurocore.adapters.discover_adapters is discover_adapters


@pytest.mark.parametrize("layer", [0, 17])
def test_there_are_sixteen_layers(layer: int) -> None:
    """Other numbers have no adapter."""
    with pytest.raises(ValueError, match=f"Layer {layer} not in 1-16"):
        create_adapter(layer)


def test_every_layer_keeps_the_interface() -> None:
    """The first line of the bitstreams, the observables and the numbers to follow."""
    for number in range(1, 17):
        adapter = create_adapter(number)
        assert isinstance(adapter, BaseStochasticAdapter)
        bits = np.asarray(adapter.step_jax(dt=0.01))
        assert set(np.unique(bits)) <= {0, 1}
        assert bits.shape == np.asarray(adapter.encode(None)).shape
        assert all(np.isfinite(value) for value in adapter.get_metrics().values())


def test_an_adapter_of_an_installed_package_is_found(install: _Install) -> None:
    """It is registered under the name of its entry point; a second call changes nothing."""
    install("decay_adapter", "Decay = decay_adapter:Decay", "class Decay:\n    half_life = 2.0\n")
    for _ in range(2):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            found = discover_adapters(include_first_party=False)
        assert found["Decay"].__name__ == "Decay"
        assert registry.get("adapter", "Decay") is found["Decay"]
    assert "Decay" not in discover_adapters(include_entry_points=False)


@pytest.mark.parametrize(
    ("entry", "code", "reason"),
    [
        ("Broken = {}:Missing", "", "AttributeError: .*Missing"),
        ("Broken = {}:Adapter", "import a_module_that_nobody_has", "ModuleNotFoundError: .*nobody"),
        ("Broken = {}:Adapter", "raise RuntimeError('no licence')", "RuntimeError: no licence"),
        ("Broken = {}:adapter", "adapter = 3", "TypeError: 3 is not a class"),
        ("neuroml = {}:Other", "class Other: ...", "ValueError: another class is registered as"),
    ],
)
def test_a_broken_adapter_is_named_and_hides_no_other(
    install: _Install, entry: str, code: str, reason: str
) -> None:
    """The warning says which package it was and why; the adapter beside it is found."""
    install("broken_adapter", entry.format("broken_adapter"), code)
    install("working_adapter", "Working = working_adapter:Working", "class Working: ...")
    name = entry.split()[0]
    with pytest.warns(RuntimeWarning, match=f"{name!r} of broken_adapter is left out: {reason}"):
        found = discover_adapters()
    assert "Working" in found
    assert "Broken" not in found
    assert "Broken" not in registry.list("adapter")
    assert found["neuroml"] is registry.get("adapter", "neuroml") is NeuroMLImporter


def test_a_name_that_was_taken_before_is_not_given_away() -> None:
    """The own adapters are not registered over a class of the user."""
    registry.clear("adapter")
    try:
        registry.register("adapter", "sonata")(dict)
        with pytest.raises(ValueError, match="another class is registered as 'sonata'"):
            discover_adapters(include_entry_points=False)
        assert registry.get("adapter", "sonata") is dict
    finally:
        registry.clear("adapter")
        importlib.reload(holonomic)


def test_the_neuroml_class_reads_a_cell(tmp_path: Path) -> None:
    """A leaky cell with a time constant of 20 ms becomes a neuron."""
    path = tmp_path / "lif.nml"
    path.write_text(
        """<neuroml xmlns="http://www.neuroml.org/schema/neuroml2" id="test">
             <iafTauCell id="lif" tau="20ms" leakReversal="-65mV" thresh="-55mV" reset="-70mV"/>
           </neuroml>""",
        encoding="utf-8",
    )
    (cell,) = NeuroMLImporter.import_cells(path)
    assert cell.cell_type == "StochasticLIFNeuron"
    assert type(NeuroMLImporter.create_neuron(cell)).__name__ == "StochasticLIFNeuron"


def test_the_sonata_class_reads_a_network(tmp_path: Path) -> None:
    """Two nodes without edges, in the smallest file that the specification allows."""
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "nodes.h5"
    with h5py.File(path, "w") as file:
        file.attrs["magic"] = np.uint32(0x0A7A)
        file.attrs["version"] = np.array([0, 1], dtype=np.uint32)
        group = file.create_group("nodes/exc")
        group.create_dataset("node_type_id", data=np.zeros(2, dtype=int))
        group.create_dataset("node_group_id", data=np.zeros(2, dtype=np.uint32))
        group.create_dataset("node_group_index", data=np.arange(2, dtype=np.uint64))
        group.create_group("0")
    network = SONATAImporter.import_network(path)
    assert (network.n_nodes, network.n_edges) == (2, 0)


def test_the_spike_class_converts_times() -> None:
    """Bitstreams by unit, currents by step, and rates of 2 and 1 Hz against 100."""
    times = {0: np.array([0.0, 2.0]), 1: np.array([1.0])}
    bits = SpikeInterfaceImporter.to_bitstreams(times, duration_ms=4.0)
    assert bits.tolist() == [[1, 0, 1, 0], [0, 1, 0, 0]]
    currents = SpikeInterfaceImporter.to_population_input(times, duration_ms=4.0)
    assert currents.tolist() == bits.T.tolist()
    probabilities = SpikeInterfaceImporter.to_probabilities(times, duration_ms=1000.0)
    np.testing.assert_allclose(probabilities, [0.02, 0.01])
